"""Prometheus metrics at /metrics: what Mimic does and how well it reads, in production terms.

No extra dependency: the text exposition format is small. Counters and histograms are fed by
the dashboard's events (every event already passes through the EventBus), and the model-quality
gauges are read from the Model health report when Prometheus scrapes.

    mimic_documents_total{status}          invoices entered / skipped / failed
    mimic_document_seconds                 time to enter one invoice (histogram)
    mimic_read_seconds                     time to read one document (histogram)
    mimic_fields_to_check_total            values sent to a person for a check
    mimic_steps_total{strategy,healed}     agent actions, and how each element was found
    mimic_step_latency_ms                  time to find and act on one element (histogram)
    mimic_runs_total, mimic_run_active     runs started, and whether one is going on now
    mimic_values_checked_total             values a person approved or corrected (in use)
    mimic_values_corrected_total{field}    of those, values the person had to correct
    mimic_checker_errors_caught_ratio      share of real mistakes the checker flagged, in use
    mimic_drift_psi{feature}               new documents against what the checker learned from
    mimic_model_info{role,model}           which models are in use
"""

from __future__ import annotations

import threading
from collections import defaultdict

_LOCK = threading.Lock()
_COUNTERS: dict[str, dict[tuple, float]] = defaultdict(lambda: defaultdict(float))
_HISTS: dict[str, dict] = {}
_GAUGES: dict[str, float] = {"mimic_run_active": 0.0}
BUCKETS = {
    "mimic_document_seconds": (1, 2, 5, 10, 20, 30, 60, 120),
    "mimic_read_seconds": (1, 2, 5, 10, 20, 30, 60, 120),
    "mimic_step_latency_ms": (10, 50, 100, 250, 500, 1000, 2500, 5000, 10000),
}
HELP = {
    "mimic_documents_total": ("counter", "Invoices processed, by outcome"),
    "mimic_fields_to_check_total": ("counter", "Values sent to a person for a check"),
    "mimic_steps_total": ("counter", "Agent actions, by how the element was found"),
    "mimic_runs_total": ("counter", "Runs started"),
    "mimic_values_checked_total": ("counter", "Values a person approved or corrected"),
    "mimic_values_corrected_total": ("counter", "Values a person had to correct, by field"),
    "mimic_document_seconds": ("histogram", "Seconds to enter one invoice"),
    "mimic_read_seconds": ("histogram", "Seconds to read one document"),
    "mimic_step_latency_ms": ("histogram", "Milliseconds to find and act on one element"),
    "mimic_run_active": ("gauge", "1 while a run is going on"),
}


def inc(name: str, labels: dict | None = None, value: float = 1.0) -> None:
    key = tuple(sorted((labels or {}).items()))
    with _LOCK:
        _COUNTERS[name][key] += value


def observe_value(name: str, value: float) -> None:
    buckets = BUCKETS[name]
    with _LOCK:
        h = _HISTS.setdefault(name, {"counts": [0] * len(buckets), "sum": 0.0, "count": 0})
        for i, edge in enumerate(buckets):
            if value <= edge:
                h["counts"][i] += 1
        h["sum"] += value
        h["count"] += 1


def observe(event: dict) -> None:
    """Called for every dashboard event (EventBus.publish)."""
    kind = event.get("type")
    if kind == "run_started":
        inc("mimic_runs_total")
        _GAUGES["mimic_run_active"] = 1.0
    elif kind in ("run_done", "error"):
        _GAUGES["mimic_run_active"] = 0.0
    elif kind == "task_done":
        status = {"ok": "entered"}.get(event.get("status"), event.get("status") or "unknown")
        inc("mimic_documents_total", {"status": status})
        if event.get("status") == "ok" and event.get("ms"):
            observe_value("mimic_document_seconds", event["ms"] / 1000)
    elif kind == "reading":
        if event.get("seconds") is not None:
            observe_value("mimic_read_seconds", float(event["seconds"]))
        inc("mimic_fields_to_check_total", value=float(event.get("to_check") or 0))
    elif kind == "step":
        inc("mimic_steps_total", {"strategy": str(event.get("strategy") or "none"),
                                  "healed": str(bool(event.get("healed"))).lower(),
                                  "success": str(bool(event.get("success"))).lower()})  # fmt: skip
        if event.get("latency_ms") is not None:
            observe_value("mimic_step_latency_ms", float(event["latency_ms"]))


def checked(field: str, corrected: bool) -> None:
    """A person approved (or corrected) one value: mimic.learning calls this."""
    inc("mimic_values_checked_total")
    if corrected:
        inc("mimic_values_corrected_total", {"field": field})


def _labels(key: tuple) -> str:
    if not key:
        return ""
    inner = ",".join(f'{k}="{str(v).replace(chr(92), "").replace(chr(34), "")}"' for k, v in key)
    return "{" + inner + "}"


def _quality() -> list[str]:
    """Gauges read from the Model health report (files in ~/.mimic), at scrape time."""
    from mimic.config import get_settings

    lines = []
    try:
        from mimic import health

        h = health.report()
        caught = h["checker_in_use"].get("errors_caught")
        if caught is not None:
            lines += ["# HELP mimic_checker_errors_caught_ratio Share of real mistakes flagged",
                      "# TYPE mimic_checker_errors_caught_ratio gauge",
                      f"mimic_checker_errors_caught_ratio {caught}"]  # fmt: skip
        if h["drift"]:
            lines += ["# HELP mimic_drift_psi Population stability index against training data",
                      "# TYPE mimic_drift_psi gauge"]  # fmt: skip
            lines += [f'mimic_drift_psi{{feature="{d["feature"]}"}} {d["psi"]}' for d in h["drift"]]
    except Exception:  # noqa: BLE001 - metrics must never break the scrape
        pass
    s = get_settings()
    lines += ["# HELP mimic_model_info Models in use", "# TYPE mimic_model_info gauge",
              f'mimic_model_info{{role="vision",model="{s.vision_model}"}} 1',
              f'mimic_model_info{{role="text",model="{s.planner_model}"}} 1']  # fmt: skip
    return lines


def render() -> str:
    lines = []
    with _LOCK:
        for name in sorted(set(_COUNTERS) | {"mimic_runs_total", "mimic_documents_total"}):
            kind, text = HELP.get(name, ("counter", name))
            lines += [f"# HELP {name} {text}", f"# TYPE {name} {kind}"]
            series = _COUNTERS.get(name) or {(): 0.0}
            lines += [f"{name}{_labels(k)} {v:g}" for k, v in sorted(series.items())]
        for name, buckets in BUCKETS.items():
            kind, text = HELP[name]
            h = _HISTS.get(name, {"counts": [0] * len(buckets), "sum": 0.0, "count": 0})
            lines += [f"# HELP {name} {text}", f"# TYPE {name} histogram"]
            lines += [
                f'{name}_bucket{{le="{e:g}"}} {c}'
                for e, c in zip(buckets, h["counts"], strict=True)
            ]
            lines += [f'{name}_bucket{{le="+Inf"}} {h["count"]}', f"{name}_sum {h['sum']:g}",
                      f"{name}_count {h['count']}"]  # fmt: skip
        for name, value in _GAUGES.items():
            kind, text = HELP[name]
            lines += [f"# HELP {name} {text}", f"# TYPE {name} {kind}", f"{name} {value:g}"]
    lines += _quality()
    return "\n".join(lines) + "\n"


def reset() -> None:  # tests
    with _LOCK:
        _COUNTERS.clear()
        _HISTS.clear()
        _GAUGES["mimic_run_active"] = 0.0
