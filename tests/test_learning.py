"""Continuous learning: approvals become training rows; a challenger replaces the champion
only when it catches more of the newest mistakes."""

import json

from mimic import checker, learning
from mimic.checker import FieldChecker
from mimic.extract import Extracted, Extraction, FieldSpec
from mimic.learning import Learner, retrain

SPECS = [FieldSpec("vendor", "Vendor", "text"), FieldSpec("total", "Total", "number")]


class Reader:
    model = "m"

    def __init__(self):
        self.history = {}


def test_an_approval_becomes_labelled_rows(tmp_path):
    reader = Reader()
    read = {"vendor": Extracted("ACME", 0.9, "ACME"), "total": Extracted("10.00", 0.9, "10.00")}
    ex = Extraction("a.pdf", read, 1.0, "text-layer")
    reader.history["a.pdf"] = (ex, SPECS)
    learner = Learner(reader, tmp_path / "c.jsonl")
    assert learner.record("a.pdf", {"vendor": "ACME", "total": "100.00"}) == 2
    rows = {r["field"]: r for r in map(json.loads, (tmp_path / "c.jsonl").read_text().splitlines())}
    assert (
        rows["vendor"]["wrong"] == 0 and rows["total"]["wrong"] == 1
    )  # the person fixed the total
    assert rows["total"]["benchmark"] == "use"
    assert learner.record("never-read.pdf", {"vendor": "X"}) == 0


def _use_rows(path, n, seed=3):
    """Rows from use where the shape of a value says more than the confidence."""
    import random

    rng = random.Random(seed)
    lines = []
    for i in range(n):
        spec = SPECS[i % 2]
        odd = rng.random() < 0.15
        got = Extracted("12" if odd else "12.50", rng.uniform(0.3, 1), "12", "")
        row = checker.features(spec if odd else SPECS[1], got, "image")
        row |= {"wrong": int(odd and rng.random() < 0.8), "field": "total", "document": f"use/d{i}",
                "benchmark": "use", "model": "m", "time": i}  # fmt: skip
        lines.append(json.dumps(row))
    path.write_text("\n".join(lines) + "\n")


def test_the_challenger_is_promoted_only_if_it_catches_more(tmp_path, monkeypatch):
    monkeypatch.setattr(learning, "DATA_PATH", tmp_path / "no-benchmarks.jsonl")
    monkeypatch.setattr(checker, "MODEL_DIR", tmp_path / "local-model")
    monkeypatch.setattr(learning, "_promote", lambda out, report: {"version": "2"})
    monkeypatch.setattr(FieldChecker, "load", classmethod(
        lambda cls, path=None: None if path is None else _load(path)))  # fmt: skip
    _use_rows(tmp_path / "c.jsonl", 400)
    result = retrain(tmp_path / "c.jsonl", tmp_path / "candidate")
    assert result["outcome"] == "promoted" and result["challenger"] > result["champion"]
    assert learning.status()["history"][-1]["outcome"] == "promoted"


_ORIGINAL_LOAD = FieldChecker.load.__func__


def _load(path):
    return _ORIGINAL_LOAD(FieldChecker, path)


def test_no_mistakes_to_judge_keeps_the_champion(tmp_path, monkeypatch):
    monkeypatch.setattr(learning, "DATA_PATH", tmp_path / "none.jsonl")
    path = tmp_path / "c.jsonl"
    row = checker.features(SPECS[0], Extracted("ACME", 0.9, "ACME"), "image")
    meta = {"wrong": 0, "field": "vendor", "model": "m"}
    lines = [json.dumps(row | meta | {"document": f"use/{i}", "time": i}) for i in range(80)]
    path.write_text("\n".join(lines) + "\n")
    assert retrain(path, tmp_path / "candidate")["outcome"] == "kept"


def test_retraining_waits_for_enough_new_corrections(tmp_path):
    reader = Reader()
    learner = Learner(reader, tmp_path / "c.jsonl")
    assert not learner.due() and learner.maybe_retrain() is None
