"""Continuous learning: what people correct in the dashboard trains the field checker.

Every invoice approved in the dashboard becomes labelled rows: each value Mimic read is
"right" if the person kept it, "wrong" if they changed it. Every RETRAIN_EVERY new rows, a
challenger checker is trained on everything (benchmarks + use) and compared with the champion
(the version in production) on the most recent corrections, which neither was trained on.
The challenger is promoted only if it catches more mistakes for the same number of checks.

    ~/.mimic/corrections.jsonl     rows from use, appended
    ~/.mimic/learning.json         when the checker was last trained, and what happened
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from mimic.checker import DATA_PATH, FieldChecker, features, load_rows, rule_score, train
from mimic.config import get_settings

RETRAIN_EVERY = 60  # new labelled fields (about 12 invoices of 5 fields)
HOLDOUT = 0.25  # the most recent share of corrections, kept to judge champion vs challenger


def _home() -> Path:
    return Path(get_settings().mimic_home)


def corrections_path() -> Path:
    return _home() / "corrections.jsonl"


def state_path() -> Path:
    return _home() / "learning.json"


def _state() -> dict:
    try:
        return json.loads(state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"rows_at_last_training": 0, "history": []}


class Learner:
    """Turns approvals into labelled rows, and retrains when enough have come in."""

    def __init__(self, extractor, path: Path | None = None):
        self.extractor = extractor
        self.path = path or corrections_path()

    def record(self, document: str, final: dict) -> int:
        """One approved invoice: compare what was read with what the person kept."""
        from mimic.extract import _same

        seen = getattr(self.extractor, "history", {}).get(document)
        if seen is None:
            return 0
        ex, specs = seen
        doubtful = set(ex.uncertain())
        supplier = next((str(final[s.parameter]) for s in specs
                         if s.is_vendor() and final.get(s.parameter)), "")  # fmt: skip
        rows = []
        for spec in specs:
            got = ex.fields.get(spec.parameter)
            if got is None or spec.parameter not in final:
                continue
            row = features(spec, got, ex.source)
            kept = got.value is not None and _same(got.value, final[spec.parameter])
            row |= {"wrong": int(not kept), "field": spec.parameter,
                    "document": f"use/{document}/{time.time():.0f}", "benchmark": "use",
                    "model": self.extractor.model, "time": time.time(),
                    "flagged": int(spec.parameter in doubtful), "supplier": supplier}  # fmt: skip
            rows.append(row)
        from mimic import metrics

        for row in rows:
            metrics.checked(row["field"], bool(row["wrong"]))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        return len(rows)

    def due(self) -> bool:
        rows = load_rows(self.path) if self.path.exists() else []
        return len(rows) - _state()["rows_at_last_training"] >= RETRAIN_EVERY

    def maybe_retrain(self, publish=lambda e: None, wait: bool = False) -> threading.Thread | None:
        """Retrain in the background when enough new corrections came in."""
        if not self.due():
            return None
        thread = threading.Thread(target=self._retrain_safely, args=(publish,), daemon=True)
        thread.start()
        if wait:
            thread.join()
        return thread

    def _retrain_safely(self, publish) -> None:
        try:
            publish({"type": "model_update", **retrain(self.path)})
        except Exception as exc:  # noqa: BLE001 - learning never breaks the dashboard
            publish({"type": "model_update", "outcome": "error", "detail": str(exc)})


def _caught_at(scores: list[float], y: list[int], budget: int) -> float:
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:budget]
    return sum(y[i] for i in order) / max(sum(y), 1)


def retrain(corrections: Path | None = None, out: Path | None = None) -> dict:
    """Champion vs challenger on the most recent corrections; promote only on a real gain."""
    corrections = corrections or corrections_path()
    out = out or _home() / "models" / "field_checker_candidate"
    use = load_rows(corrections) if corrections.exists() else []
    bench = load_rows(DATA_PATH) if DATA_PATH.exists() else []
    use.sort(key=lambda r: r.get("time", 0))
    cut = int(len(use) * (1 - HOLDOUT))
    learn, judge = bench + use[:cut], use[cut:]
    state = _state()
    state["rows_at_last_training"] = len(use)
    result = {
        "rows_from_use": len(use),
        "rows_from_benchmarks": len(bench),
        "judged_on": len(judge),
    }
    y = [r["wrong"] for r in judge]
    if not judge or not any(y):
        result |= {
            "outcome": "kept",
            "detail": "no mistakes among the newest corrections to judge on",
        }
    else:
        try:
            report = train(learn, out)
        except ValueError as exc:
            report = {"chosen": "rule", "detail": str(exc)}
        champion = FieldChecker.load()
        champ_scores = champion.scores(judge) if champion else [rule_score(r) for r in judge]
        cut_off = champion.threshold if champion else 0.5
        # Same number of checks for both: what the champion asks a person to check today.
        budget = max(sum(sc >= cut_off for sc in champ_scores), round(0.1 * len(judge)), 1)
        result["champion"] = round(_caught_at(champ_scores, y, int(budget)), 4)
        if report.get("chosen") in (None, "rule"):
            result |= {"outcome": "kept", "detail": report.get("detail", "no model beat the rule")}
        else:
            challenger = FieldChecker.load(out / "checker.json")
            result["challenger"] = round(_caught_at(challenger.scores(judge), y, int(budget)), 4)
            if result["challenger"] > result["champion"]:
                result |= {"outcome": "promoted", **_promote(out, report)}
            else:
                result |= {
                    "outcome": "kept",
                    "detail": "the challenger did not catch more mistakes",
                }
    state["history"] = (
        state.get("history", []) + [{"time": time.strftime("%Y-%m-%d %H:%M"), **result}]
    )[-50:]
    state_path().parent.mkdir(parents=True, exist_ok=True)
    state_path().write_text(json.dumps(state, indent=2), encoding="utf-8")
    return result


def _promote(out: Path, report: dict) -> dict:
    """Register the challenger in MLflow and make it the one Mimic uses."""
    from mimic import checker, tracking

    run = tracking.log_run("mimic-field-checker", "field checker (from use)",
                           {"chosen": report["chosen"], "source": "use"},
                           {k: v for k, v in report.items() if isinstance(v, dict)},
                           model=("checker", out))  # fmt: skip
    version = (run or {}).get("version")
    if version:
        tracking.promote("checker", version)
    else:  # MLflow off: the candidate replaces the local model
        import shutil

        shutil.copytree(out, checker.MODEL_DIR, dirs_exist_ok=True)
    checker._LOADED.pop("checker", None)  # the next reading loads the new champion
    return {"version": version}


def status() -> dict:
    rows = load_rows(corrections_path()) if corrections_path().exists() else []
    state = _state()
    new = len(rows) - state["rows_at_last_training"]
    return {"rows_from_use": len(rows), "corrected": sum(r["wrong"] for r in rows),
            "next_training_in": max(RETRAIN_EVERY - new, 0),
            "history": state.get("history", [])[-10:]}  # fmt: skip
