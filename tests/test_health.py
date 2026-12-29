"""Model health: corrections from use, the checker in use, and drift."""

import json

from fastapi.testclient import TestClient

from mimic import health, learning
from mimic.health import psi
from mimic.server import create_app


def test_psi_is_zero_for_the_same_data_and_high_when_it_moves():
    same = [i / 100 for i in range(100)]
    assert psi(same, same) < 0.01
    assert psi(same, [0.9 + i / 1000 for i in range(100)]) > 0.25


def test_the_health_report_reads_what_people_corrected(tmp_path, monkeypatch):
    rows = []
    for i in range(40):
        wrong = int(i % 5 == 0)
        rows.append({
            "confidence": 0.9, "src_image": 1.0, "wrong": wrong, "document": f"use/{i}",
            "field": "total" if i % 2 else "vendor", "model": "m", "time": 1_767_000_000 + i,
            "flagged": wrong if i % 10 else 0, "supplier": "AquaNet" if i < 20 else "TeleLink",
        })  # fmt: skip
    path = tmp_path / "corrections.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(learning, "corrections_path", lambda: path)
    monkeypatch.setattr(health, "DATA_PATH", tmp_path / "bench.jsonl")
    out = health.report()
    assert out["values_checked_by_people"] == 40 and out["corrected"] == 8
    assert {f["name"] for f in out["fields"]} == {"total", "vendor"}
    assert out["checker_in_use"]["errors_caught"] == 0.5  # 4 of the 8 corrected values were flagged
    assert out["suppliers"][0]["name"] in ("AquaNet", "TeleLink")
    assert out["drift"] == []  # 40 values: too few to say anything about drift
    monkeypatch.setattr(health, "MIN_ROWS", 10)
    (tmp_path / "bench.jsonl").write_text("".join(json.dumps(r | {"document": f"b/{i}"}) + "\n"
                                                  for i, r in enumerate(rows)))  # fmt: skip
    assert len(health.report()["drift"]) == len(health.DRIFT_FEATURES)


def test_the_health_page_answers_with_nothing_yet():
    r = TestClient(create_app()).get("/api/health")
    assert r.status_code == 200 and r.json()["values_checked_by_people"] >= 0
