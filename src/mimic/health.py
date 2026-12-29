"""Model health: how Mimic's reading and its checker do in real use, and whether the documents
it sees now still look like the ones it learned from.

Everything comes from what is already kept on this computer: the corrections people make
(~/.mimic/corrections.jsonl), the benchmark rows the checker was trained on, the model in
production and its evaluation, and the learning history.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

from mimic import learning
from mimic.checker import DATA_PATH, FieldChecker, load_rows

MIN_ROWS = 100  # values on each side before drift is measured
MIN_MISTAKES = 5  # corrected values before the checker's rates in use are shown
DRIFT_FEATURES = ["confidence", "src_image", "src_text_layer", "src_text", "note_disagree",
                  "note_not_in_text", "length", "digit_ratio"]  # fmt: skip


def psi(expected: list[float], actual: list[float], bins: int = 10) -> float:
    """Population stability index: 0 = same distribution, above 0.25 = it moved a lot."""
    if not expected or not actual:
        return 0.0
    lo, hi = min(expected + actual), max(expected + actual)
    if hi == lo:
        return 0.0
    width = (hi - lo) / bins

    def shares(values):
        counts = Counter(min(int((v - lo) / width), bins - 1) for v in values)
        return [(counts.get(i, 0) + 0.5) / (len(values) + 0.5 * bins) for i in range(bins)]

    e, a = shares(expected), shares(actual)
    return round(sum((ai - ei) * math.log(ai / ei) for ei, ai in zip(e, a, strict=True)), 4)


def _level(value: float) -> str:
    return "stable" if value < 0.1 else "moving" if value < 0.25 else "drifting"


def report(recent: int = 300) -> dict:
    use = load_rows(learning.corrections_path()) if learning.corrections_path().exists() else []
    use.sort(key=lambda r: r.get("time", 0))
    bench = load_rows(DATA_PATH) if DATA_PATH.exists() else []

    # Reading quality from use: how often people had to change a value
    by_field = defaultdict(lambda: [0, 0])
    by_supplier = defaultdict(lambda: [0, 0])
    by_week = defaultdict(lambda: [0, 0])
    for r in use:
        day = time.strftime("%Y-%m-%d", time.localtime(r.get("time", 0)))
        keys = ((by_field, r.get("field", "?")), (by_supplier, r.get("supplier") or "?"),
                (by_week, day))  # fmt: skip
        for table, key in keys:
            table[key][0] += r["wrong"]
            table[key][1] += 1

    def rates(table, top=None):
        items = sorted(table.items(), key=lambda kv: (-kv[1][0], kv[0]))
        return [{"name": k, "corrected": c, "values": n, "rate": round(c / n, 4)}
                for k, (c, n) in items[:top]]  # fmt: skip

    # The checker in real use: of what it flagged, how much was really wrong, and the reverse
    flagged = [r for r in use if "flagged" in r]
    caught = sum(1 for r in flagged if r["flagged"] and r["wrong"])
    wrong_seen = sum(r["wrong"] for r in flagged)
    n_flags = sum(r["flagged"] for r in flagged)
    enough = wrong_seen >= MIN_MISTAKES  # a rate on 1 or 2 mistakes says nothing
    checker_use = {
        "values": len(flagged),
        "flagged": n_flags,
        "mistakes": wrong_seen,
        "precision": round(caught / n_flags, 4) if enough and n_flags else None,
        "errors_caught": round(caught / wrong_seen, 4) if enough else None,
    }

    # Drift: the newest documents compared with what the checker learned from
    latest = use[-recent:]
    drift = []
    if len(latest) >= MIN_ROWS and len(bench) >= MIN_ROWS:  # PSI on a handful of values is noise
        for name in DRIFT_FEATURES:
            value = psi([r.get(name, 0.0) for r in bench], [r.get(name, 0.0) for r in latest])
            drift.append({"feature": name, "psi": value, "level": _level(value)})

    model = FieldChecker.load()
    production = None
    if model is not None:
        from mimic import tracking

        meta = {}
        for folder in (tracking.production_dir("checker"),):
            if folder and (folder / "checker.meta.json").exists():
                meta = json.loads((folder / "checker.meta.json").read_text(encoding="utf-8"))
        local = Path("models/field_checker/checker.meta.json")
        if not meta and local.exists():
            meta = json.loads(local.read_text(encoding="utf-8"))
        production = {"kind": model.kind, "threshold": round(model.threshold, 4),
                      "calibrated": bool(model.platt), "trained": meta.get("trained"),
                      "trained_on": meta.get("fields"), "evaluation": meta.get("evaluation"),
                      "version": tracking.production_version("checker")}  # fmt: skip
    memory_file = Path(learning._home()) / "memory.jsonl"
    suppliers = set()
    if memory_file.exists():
        for line in memory_file.read_text(encoding="utf-8").splitlines():
            try:
                suppliers.add(json.loads(line).get("vendor"))
            except ValueError:
                continue
    return {
        "values_checked_by_people": len(use),
        "corrected": sum(r["wrong"] for r in use),
        "fields": rates(by_field),
        "suppliers": rates(by_supplier, top=8),
        "days": sorted(rates(by_week), key=lambda d: d["name"])[-30:],
        "checker_in_use": checker_use,
        "checker": production,
        "drift": drift,
        "drift_compared": {
            "benchmark_rows": len(bench),
            "recent_rows": len(latest),
            "needed": MIN_ROWS,
        },  # fmt: skip
        "memory": {"suppliers": len(suppliers - {None})},
        "learning": learning.status(),
    }
