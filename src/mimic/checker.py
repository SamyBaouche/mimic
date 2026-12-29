"""Which values Mimic read are probably wrong: a small model trained on its own mistakes.

Every field read becomes a row of features: the reader's confidence, whether the document's
own text confirmed it, whether two readings agreed, whether a fix was applied, and the shape
of the value. Benchmarks with known answers (real SROIE receipts, generated invoices) label
each row right or wrong. The model then replaces the fixed "confidence below 0.6" rule that
decides which values a person must check.

    mimic extract receipts --n 300            # collects rows in reports/field_features.jsonl
    mimic extract eval --docs ...             # more rows
    mimic extract checker                     # trains, compares with the rule, registers it

Evaluation is grouped by document (no document on both sides) and compared at the same
review budget as the rule: which one catches more wrong values when a person checks the same
number of fields.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

DATA_PATH = Path("reports/field_features.jsonl")
MODEL_DIR = Path("models/field_checker")
RULE_CONFIDENCE = 0.6  # the rule the model replaces (extract.LOW_CONFIDENCE)

FEATURE_NAMES = [
    "confidence", "empty",
    "kind_text", "kind_number", "kind_date", "kind_option",
    "src_text_layer", "src_image", "src_text",
    "note_not_in_text", "note_disagree", "note_fixed", "note_total", "note_ambiguous",
    "note_not_on_document",
    "changed_from_print", "length", "digit_ratio", "upper_ratio", "punct_ratio",
    "has_cents", "log_amount", "year_offset", "company_suffix",
]  # fmt: skip

_SUFFIX = re.compile(
    r"\b(sdn\.? ?bhd|s/b|bhd|inc|ltd|llc|limited|corp|co\.|gmbh|sarl|enr|ltée)\b", re.I
)


def features(spec, got, source: str) -> dict:
    """One field read -> numbers the model understands."""
    value = "" if got.value is None else str(got.value)
    raw = "" if got.raw is None else str(got.raw)
    note = (got.note or "").lower()
    n = max(len(value), 1)
    amount = 0.0
    if spec.kind == "number":
        try:
            amount = math.log10(1 + abs(float(value)))
        except ValueError:
            amount = 0.0
    year = re.match(r"(\d{4})-", value) if spec.kind == "date" else None
    return {
        "confidence": float(got.confidence or 0.0),
        "empty": float(got.value is None),
        "kind_text": float(spec.kind == "text"),
        "kind_number": float(spec.kind == "number"),
        "kind_date": float(spec.kind == "date"),
        "kind_option": float(spec.kind == "option"),
        "src_text_layer": float(source == "text-layer"),
        "src_image": float(source == "image"),
        "src_text": float(source == "text"),
        "note_not_in_text": float("not found in the document" in note),
        "note_disagree": float("disagree" in note),
        "note_fixed": float("fixed from" in note),
        "note_total": float("total" in note),
        "note_ambiguous": float("ambiguous" in note),
        "note_not_on_document": float("not on the document" in note),
        "changed_from_print": float(bool(raw) and spec.kind == "text" and raw.strip() != value),
        "length": min(len(value), 60) / 60,
        "digit_ratio": sum(c.isdigit() for c in value) / n,
        "upper_ratio": sum(c.isupper() for c in value) / n,
        "punct_ratio": sum(not c.isalnum() and not c.isspace() for c in value) / n,
        "has_cents": float(spec.kind == "number" and "." in value),
        "log_amount": amount,
        "year_offset": min(abs(int(year.group(1)) - time.localtime().tm_year), 10) / 10
        if year
        else 0.0,
        "company_suffix": float(spec.kind == "text" and bool(_SUFFIX.search(value))),
    }


def vector(row: dict) -> list[float]:
    return [float(row.get(k, 0.0)) for k in FEATURE_NAMES]


def rule_score(row: dict) -> float:
    """The fixed rule, as a score: flagged when empty or confidence below 0.6."""
    return 1.0 if row["empty"] or row["confidence"] < RULE_CONFIDENCE else 0.0


# ---------------------------------------------------------------- collecting rows


def log_rows(extraction, specs, wrong: dict[str, bool], benchmark: str, model: str,
             path: Path = DATA_PATH) -> None:  # fmt: skip
    """Append one labelled row per field of one document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for spec in specs:
            got = extraction.fields.get(spec.parameter)
            if got is None or spec.parameter not in wrong:
                continue
            row = features(spec, got, getattr(extraction, "source", "image"))
            row |= {"wrong": int(wrong[spec.parameter]), "field": spec.parameter,
                    "document": f"{benchmark}/{extraction.document}", "benchmark": benchmark,
                    "model": model}  # fmt: skip
            f.write(json.dumps(row) + "\n")


def load_rows(path: Path = DATA_PATH) -> list[dict]:
    """Rows, keeping the latest reading of each (document, field, model)."""
    rows: dict[tuple, dict] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        rows[(row.get("document"), row.get("field"), row.get("model"))] = row
    return list(rows.values())


# ---------------------------------------------------------------- the model


class FieldChecker:
    """Scores each field read: the chance it is wrong. Either model kind, whichever won."""

    def __init__(self, kind: str, model, threshold: float, platt=None):
        self.kind, self.model, self.threshold = kind, model, threshold
        self.platt = platt  # [a, b]: calibrated p = sigmoid(a * logit(raw) + b)

    @classmethod
    def load(cls, path: Path | None = None) -> FieldChecker | None:
        """The version in production (MLflow), else models/field_checker. None if never trained."""
        try:
            if path is None:
                from mimic import tracking

                prod = tracking.production_dir("checker")
                path = (prod if prod else MODEL_DIR) / "checker.json"
            if not Path(path).exists():
                return None
            meta = json.loads(Path(path).with_suffix(".meta.json").read_text(encoding="utf-8"))
            if meta.get("features") != FEATURE_NAMES:
                return None  # trained on other features: the rule is used until retrained
            kind = meta.get("kind", "xgboost")
            if kind == "logreg":
                model = json.loads(Path(path).read_text(encoding="utf-8"))
            else:
                import xgboost as xgb

                model = xgb.Booster()
                model.load_model(str(path))
            return cls(kind, model, float(meta["threshold"]), meta.get("platt"))
        except Exception:  # noqa: BLE001 - never block reading: fall back to the rule
            return None

    def raw_scores(self, rows: list[dict]):
        import numpy as np

        X = np.array([vector(r) for r in rows])
        if self.kind == "logreg":
            m = self.model
            z = ((X - np.array(m["mean"])) / np.array(m["scale"])) @ np.array(m["coef"])
            return 1 / (1 + np.exp(-(z + m["intercept"])))
        import xgboost as xgb

        return self.model.predict(xgb.DMatrix(X, feature_names=FEATURE_NAMES))

    def scores(self, rows: list[dict]) -> list[float]:
        """The chance each value is wrong, calibrated: 20% means wrong about 1 time in 5."""
        raw = self.raw_scores(rows)
        if self.platt:
            raw = calibrate(raw, self.platt)
        return [float(p) for p in raw]

    def reasons(self, row: dict, k: int = 2) -> list[str]:
        """Why a value looks wrong: the features that pushed its score up the most."""
        import numpy as np

        x = np.array(vector(row))
        if self.kind == "logreg":
            m = self.model
            contrib = np.array(m["coef"]) * (x - np.array(m["mean"])) / np.array(m["scale"])
        else:
            import xgboost as xgb

            matrix = xgb.DMatrix(x[None, :], feature_names=FEATURE_NAMES)
            contrib = self.model.predict(matrix, pred_contribs=True)[0][:-1]
        out = []
        for i in np.argsort(-contrib):
            if contrib[i] <= 0 or len(out) == k:
                break
            phrase = explain(FEATURE_NAMES[i], row)
            if phrase and phrase not in out:
                out.append(phrase)
        return out


# What each feature means for the person, when it pushes the risk up.
_PHRASES = {
    "confidence": (None, "the reader was unsure"),
    "empty": ("nothing was read", None),
    "src_image": ("read from a photo or a scan", None),
    "note_not_in_text": ("not found in the document's text", None),
    "note_disagree": ("two readings disagree", None),
    "note_fixed": ("corrected from the document's text", None),
    "note_total": ("the total had to be chosen among several", None),
    "note_ambiguous": ("day and month could be swapped", None),
    "changed_from_print": ("it differs from what is printed", None),
    "has_cents": (None, "an amount without cents"),
    "length": ("an unusually long value", "a very short value"),
    "punct_ratio": ("unusual punctuation", None),
    "year_offset": ("an unusual year", None),
    "digit_ratio": ("mostly digits", "few digits"),
    "upper_ratio": ("written in capitals", None),
}


def explain(feature: str, row: dict) -> str | None:
    high, low = _PHRASES.get(feature, (None, None))
    value = row.get(feature, 0.0)
    if feature == "confidence":
        return low if value < 0.8 else None
    if feature == "has_cents":
        return low if row.get("kind_number") and not value else None
    return high if value > 0.5 or (feature == "length" and value > 0.4) else low


def _logit(p):
    import numpy as np

    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibrate(raw, platt):
    import numpy as np

    a, b = platt
    return 1 / (1 + np.exp(-(a * _logit(raw) + b)))


def _fit_platt(raw, y) -> list[float]:
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(C=100.0).fit(_logit(raw).reshape(-1, 1), y)
    return [float(model.coef_[0][0]), float(model.intercept_[0])]


def reliability(p, y, bins: int = 10) -> dict:
    """Expected calibration error, Brier score and the reliability curve."""
    import numpy as np

    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    curve, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        inside = (p >= lo) & (p < hi) if hi < 1 else (p >= lo)
        if inside.any():
            gap = abs(p[inside].mean() - y[inside].mean())
            ece += inside.mean() * gap
            curve.append([round(float(p[inside].mean()), 4), round(float(y[inside].mean()), 4),
                          int(inside.sum())])  # fmt: skip
    return {"ece": round(float(ece), 4), "brier": round(float(((p - y) ** 2).mean()), 4),
            "curve": curve}  # fmt: skip


_LOADED: dict = {}


def default_checker() -> FieldChecker | None:
    if "checker" not in _LOADED:
        _LOADED["checker"] = FieldChecker.load()
    return _LOADED["checker"]


# ---------------------------------------------------------------- training


def _metrics(y, scores, flagged) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    both = 0 < sum(y) < len(y)
    caught = sum(1 for t, f in zip(y, flagged, strict=True) if t and f)
    return {
        "pr_auc": round(float(average_precision_score(y, scores)), 4) if both else None,
        "roc_auc": round(float(roc_auc_score(y, scores)), 4) if both else None,
        "errors_caught": round(caught / max(sum(y), 1), 4),
        "share_reviewed": round(sum(flagged) / max(len(y), 1), 4),
        "precision": round(caught / max(sum(flagged), 1), 4),
    }


def _at_budget(scores: list[float], budget: int) -> list[bool]:
    """Flag the `budget` highest scores: same number of fields to check as the rule."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    chosen = set(order[:budget])
    return [i in chosen for i in range(len(scores))]


def train(rows: list[dict], out: Path = MODEL_DIR, seed: int = 42, folds: int = 5) -> dict:
    """Grouped cross-validation (by document) of the rule, logistic regression and XGBoost,
    then XGBoost fitted on everything with a threshold that keeps the rule's review budget."""
    import numpy as np
    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if len(rows) < 50 or sum(r["wrong"] for r in rows) < 8:
        raise ValueError(
            f"Not enough data yet: {len(rows)} fields, {sum(r['wrong'] for r in rows)} wrong. "
            "Run more benchmarks first (mimic extract receipts --n 300)."
        )
    X = np.array([vector(r) for r in rows])
    y = np.array([r["wrong"] for r in rows])
    groups = np.array([r["document"] for r in rows])
    params = {"objective": "binary:logistic", "max_depth": 3, "eta": 0.1, "subsample": 0.9,
              "min_child_weight": 2, "seed": seed, "eval_metric": "aucpr",
              "scale_pos_weight": max((len(y) - y.sum()) / max(y.sum(), 1), 1.0)}  # fmt: skip
    rounds = 150
    oof = {"rule": np.zeros(len(y)), "logreg": np.zeros(len(y)), "xgboost": np.zeros(len(y))}
    kfold = GroupKFold(n_splits=min(folds, len(set(groups))))
    for train_idx, test_idx in kfold.split(X, y, groups):
        oof["rule"][test_idx] = [rule_score(rows[i]) for i in test_idx]
        if len(set(y[train_idx])) < 2:
            continue
        logreg = make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")
        )
        logreg.fit(X[train_idx], y[train_idx])
        oof["logreg"][test_idx] = logreg.predict_proba(X[test_idx])[:, 1]
        booster = xgb.train(
            params, xgb.DMatrix(X[train_idx], y[train_idx], feature_names=FEATURE_NAMES), rounds
        )
        oof["xgboost"][test_idx] = booster.predict(
            xgb.DMatrix(X[test_idx], feature_names=FEATURE_NAMES)
        )
    rule_flags = [bool(s) for s in oof["rule"]]
    budget = sum(rule_flags)
    report = {"fields": int(len(y)), "wrong": int(y.sum()), "documents": int(len(set(groups))),
              "rule": _metrics(y, oof["rule"], rule_flags)}  # fmt: skip
    for name in ("logreg", "xgboost"):
        report[name] = _metrics(y, oof[name], _at_budget(list(oof[name]), budget))
    # The model that catches the most mistakes for the same review budget wins; it must beat
    # the rule, else the rule stays.
    best = max(("logreg", "xgboost"),
               key=lambda n: (report[n]["errors_caught"], report[n]["pr_auc"] or 0))  # fmt: skip
    if report[best]["errors_caught"] <= report["rule"]["errors_caught"]:
        report["chosen"] = "rule"
        return report
    report["chosen"] = best
    # Calibration on out-of-fold scores, judged cross-fitted (fit on half the documents,
    # measured on the other half) so the "after" number is not flattering itself.
    raw_oof = oof[best]
    half = np.array([hash(g) % 2 for g in groups])
    calibrated_oof = np.zeros(len(y))
    for side in (0, 1):
        fit, test = half != side, half == side
        if len(set(y[fit])) == 2 and test.any():
            calibrated_oof[test] = calibrate(raw_oof[test], _fit_platt(raw_oof[fit], y[fit]))
        else:
            calibrated_oof[test] = raw_oof[test]
    platt = _fit_platt(raw_oof, y)
    report["calibration"] = {
        "before": reliability(raw_oof, y),
        "after": reliability(calibrated_oof, y),
    }
    out.mkdir(parents=True, exist_ok=True)
    if best == "logreg":
        model = make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")
        )
        model.fit(X, y)
        scaler, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
        params_out = {
            "mean": scaler.mean_.tolist(),
            "scale": [float(v) or 1.0 for v in scaler.scale_],
            "coef": lr.coef_[0].tolist(),
            "intercept": float(lr.intercept_[0]),
        }
        (out / "checker.json").write_text(json.dumps(params_out), encoding="utf-8")
        fitted = model.predict_proba(X)[:, 1]
    else:
        booster = xgb.train(params, xgb.DMatrix(X, y, feature_names=FEATURE_NAMES), rounds)
        booster.save_model(str(out / "checker.json"))
        fitted = booster.predict(xgb.DMatrix(X, feature_names=FEATURE_NAMES))
    # Its threshold flags as many fields as the rule did (on the calibrated scale).
    ordered = sorted((float(v) for v in calibrate(fitted, platt)), reverse=True)
    threshold = ordered[budget - 1] if 0 < budget <= len(ordered) else 0.5
    meta = {"features": FEATURE_NAMES, "kind": best, "threshold": threshold, "platt": platt,
            "evaluation": {"model": report[best], "rule": report["rule"],
                           "ece_before": report["calibration"]["before"]["ece"],
                           "ece_after": report["calibration"]["after"]["ece"],
                           "curve": report["calibration"]["after"]["curve"]},
            "trained": time.strftime("%Y-%m-%d"), "fields": report["fields"],
            "wrong": report["wrong"]}  # fmt: skip
    (out / "checker.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    report["threshold"] = round(threshold, 4)
    return report


def main(data: Path = DATA_PATH, out: Path = MODEL_DIR) -> dict:
    from mimic import tracking

    if not Path(data).exists():
        raise SystemExit(f"No rows in {data}: run `mimic extract receipts --n 300` first.")
    rows = load_rows(data)
    try:
        report = train(rows, out)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps(report, indent=2))
    report_path = Path("reports/field_checker.json")
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    params = {k: report[k] for k in ("fields", "wrong", "documents")} | {"chosen": report["chosen"]}
    metrics = {k: v for k, v in report.items() if isinstance(v, dict)}
    if report["chosen"] == "rule":
        print("No model beat the rule on this data: the rule stays. Collect more mistakes "
              "(mimic extract receipts --n 626) and train again.")  # fmt: skip
        tracking.log_run("mimic-field-checker", "field checker (rule kept)", params, metrics,
                         files=[report_path])  # fmt: skip
        return report
    gain = report[report["chosen"]]["errors_caught"] - report["rule"]["errors_caught"]
    print(
        f"{report['chosen']} catches {gain:+.0%} of the mistakes for the same review: in use now."
    )
    run = tracking.log_run("mimic-field-checker", f"field checker ({report['chosen']})", params,
                           metrics, files=[report_path], model=("checker", out))  # fmt: skip
    if run and run.get("version") and tracking.production_version("checker") != run["version"]:
        tracking.promote("checker", run["version"])  # it beat the rule on the same data
        print(f"Promoted mimic-field-checker v{run['version']} to production.")
    return report
