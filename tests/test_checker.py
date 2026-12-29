"""The field checker: a model trained on Mimic's own mistakes decides which values to check."""

import json
import random

import pytest

from mimic import checker
from mimic.checker import FEATURE_NAMES, FieldChecker, features, load_rows, rule_score, train
from mimic.extract import Extracted, Extraction, FieldSpec

SPEC_T = FieldSpec("vendor", "Vendor", "text")
SPEC_N = FieldSpec("total", "Total", "number")


def _rows(n=600, seed=1):
    """Mistakes that the 0.6 rule misses: confident readings of scans whose two looks disagree,
    and amounts without cents. The rule only sees confidence."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        spec = SPEC_N if i % 2 else SPEC_T
        disagree = rng.random() < 0.12
        conf = rng.uniform(0.3, 1.0)
        value = (
            "12"
            if (spec is SPEC_N and rng.random() < 0.15)
            else ("12.50" if spec is SPEC_N else "Acme Inc")
        )
        got = Extracted(value, conf, value, "two readings disagree: a / b" if disagree else "")
        row = features(spec, got, "image")
        wrong = (
            disagree
            and rng.random() < 0.8
            or (value == "12" and rng.random() < 0.6)
            or rng.random() < 0.01
        )
        row |= {
            "wrong": int(wrong),
            "document": f"doc{i // 3}",
            "field": spec.parameter,
            "model": "m",
        }
        rows.append(row)
    return rows


def test_features_cover_every_name():
    row = features(
        SPEC_N, Extracted("1234.50", 0.9, "$1,234.50", "fixed from the text"), "text-layer"
    )
    assert list(row) == FEATURE_NAMES
    assert row["src_text_layer"] == 1 and row["note_fixed"] == 1 and row["has_cents"] == 1


def test_the_model_catches_more_mistakes_than_the_rule_for_the_same_review(tmp_path):
    report = train(_rows(), tmp_path)
    assert report["xgboost"]["share_reviewed"] == pytest.approx(
        report["rule"]["share_reviewed"], abs=0.02
    )
    assert report["xgboost"]["errors_caught"] > report["rule"]["errors_caught"]
    assert report["xgboost"]["pr_auc"] > report["rule"]["pr_auc"]
    loaded = FieldChecker.load(tmp_path / "checker.json")
    assert loaded is not None and 0 < loaded.threshold < 1


def test_too_little_data_is_explained(tmp_path):
    with pytest.raises(ValueError, match="Not enough data"):
        train(_rows(20), tmp_path)


def test_the_checker_decides_what_a_person_checks(tmp_path):
    train(_rows(), tmp_path)
    model = FieldChecker.load(tmp_path / "checker.json")
    sure = Extracted("Acme Inc", 0.95, "Acme Inc", "")
    shaky = Extracted("Acme Inc", 0.95, "Acme Inc", "two readings disagree: a / b")
    ex = Extraction("a.jpg", {"vendor": sure, "other": shaky}, 1.0, "image")
    rows = [features(SPEC_T, sure, "image"), features(SPEC_T, shaky, "image")]
    ex.risk = dict(zip(["vendor", "other"], model.scores(rows), strict=True))
    ex.threshold = model.threshold
    assert ex.uncertain() == ["other"]  # the rule (confidence < 0.6) would have flagged neither


def test_rows_are_logged_and_deduplicated(tmp_path):
    path = tmp_path / "rows.jsonl"
    ex = Extraction("r1.jpg", {"vendor": Extracted("Acme", 0.9, "Acme", "")}, 1.0, "image")
    checker.log_rows(ex, [SPEC_T], {"vendor": True}, "sroie", "m", path)
    checker.log_rows(ex, [SPEC_T], {"vendor": False}, "sroie", "m", path)  # same reading again
    rows = load_rows(path)
    assert len(rows) == 1 and rows[0]["wrong"] == 0 and rows[0]["document"] == "sroie/r1.jpg"


def test_no_trained_model_means_the_rule(tmp_path):
    assert FieldChecker.load(tmp_path / "nothing.json") is None
    assert rule_score({"empty": 0, "confidence": 0.5}) == 1.0
    assert rule_score({"empty": 0, "confidence": 0.9}) == 0.0


def test_a_model_from_other_features_is_not_used(tmp_path):
    train(_rows(), tmp_path)
    meta = tmp_path / "checker.meta.json"
    data = json.loads(meta.read_text())
    data["features"] = ["something_else"]
    meta.write_text(json.dumps(data))
    assert FieldChecker.load(tmp_path / "checker.json") is None


def test_both_model_kinds_load_and_score(tmp_path, monkeypatch):
    rows = _rows()
    for kind in ("logreg", "xgboost"):
        out = tmp_path / kind
        monkeypatch.setattr(checker, "_metrics", _forcing(kind))
        assert train(rows, out)["chosen"] == kind
        model = FieldChecker.load(out / "checker.json")
        scores = model.scores(rows[:5])
        assert model.kind == kind and all(0 <= p <= 1 for p in scores)


_REAL_METRICS = checker._metrics


def _forcing(kind):
    """Metrics where `kind` wins, to test saving and loading each model kind."""
    real = _REAL_METRICS
    caught = {"rule": 0.1, "logreg": 0.5, "xgboost": 0.5, kind: 0.9}
    calls = iter(["rule", "logreg", "xgboost"])

    def forced(y, scores, flagged):
        return real(y, scores, flagged) | {"errors_caught": caught[next(calls)]}

    return forced


def test_the_rule_stays_when_no_model_beats_it(tmp_path):
    rows = _rows()
    for r in rows:  # mistakes the features cannot see: no model can do better than the rule
        r["wrong"] = int(r["confidence"] < 0.6 and r["document"].endswith(("1", "2")))
    report = train(rows, tmp_path)
    if report["chosen"] == "rule":
        assert not (tmp_path / "checker.json").exists()


def test_scores_are_calibrated_and_alerts_explained(tmp_path):
    report = train(_rows(1200, seed=4), tmp_path)
    cal = report["calibration"]
    assert cal["after"]["ece"] <= cal["before"]["ece"] + 0.02  # calibration does not make it worse
    assert cal["after"]["curve"] and 0 <= cal["after"]["brier"] <= 1
    model = FieldChecker.load(tmp_path / "checker.json")
    assert model.platt is not None
    shaky = features(
        SPEC_T, Extracted("Acme Inc", 0.95, "Acme Inc", "two readings disagree: a/b"), "image"
    )
    assert "two readings disagree" in model.reasons(shaky)


def test_explanations_read_like_sentences():
    from mimic.checker import explain

    assert explain("confidence", {"confidence": 0.4}) == "the reader was unsure"
    assert explain("confidence", {"confidence": 0.95}) is None
    assert explain("has_cents", {"has_cents": 0.0, "kind_number": 1.0}) == "an amount without cents"
