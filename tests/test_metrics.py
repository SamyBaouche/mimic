import re

from fastapi.testclient import TestClient

from mimic import metrics
from mimic.events import EventBus
from mimic.server import RunManager, create_app

LINE = re.compile(r'^[a-z_]+(\{[a-z_]+="[^"]*"(,[a-z_]+="[^"]*")*\})? -?[0-9.e+Inf]+$')


def test_events_become_prometheus_metrics(tmp_path, monkeypatch):
    monkeypatch.setenv("MIMIC_HOME", str(tmp_path))
    metrics.reset()
    bus = EventBus()
    for event in [
        {"type": "run_started"},
        {"type": "reading", "seconds": 4.2, "to_check": 2},
        {
            "type": "step",
            "strategy": "selector",
            "healed": False,
            "success": True,
            "latency_ms": 120,
        },
        {
            "type": "step",
            "strategy": "embedding",
            "healed": True,
            "success": True,
            "latency_ms": 900,
        },
        {"type": "task_done", "status": "ok", "ms": 6100},
        {"type": "task_done", "status": "skipped"},
    ]:
        bus.publish(event)
    metrics.checked("total", corrected=True)
    metrics.checked("vendor", corrected=False)
    text = TestClient(create_app(RunManager(bus))).get("/metrics").text
    assert 'mimic_documents_total{status="entered"} 1' in text
    assert 'mimic_documents_total{status="skipped"} 1' in text
    assert "mimic_fields_to_check_total 2" in text
    assert 'mimic_steps_total{healed="true",strategy="embedding",success="true"} 1' in text
    assert (
        'mimic_document_seconds_bucket{le="10"} 1' in text
        and "mimic_document_seconds_count 1" in text
    )
    assert (
        'mimic_values_corrected_total{field="total"} 1' in text
        and "mimic_values_checked_total 2" in text
    )
    assert "mimic_run_active 1" in text and 'mimic_model_info{role="vision"' in text
    for line in text.splitlines():  # valid exposition format, line by line
        assert line.startswith("# ") or LINE.match(line), line
    bus.publish({"type": "run_done", "report": {}})
    assert "mimic_run_active 0" in metrics.render()
