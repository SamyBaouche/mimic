"""Supplier memory: retrieval-augmented reading. Mimic learns from every invoice a person
approves, and reads the next invoice of the same supplier with those as examples.

After an invoice is approved, its final values (with the person's corrections) are kept with
an embedding of who sent it. When a new document comes in, the closest past invoices of the
same supplier are retrieved and shown to the model as worked examples: how this supplier
writes its name, where its total is, which category it goes in. The model still reads every
value from the new document; a supplier name read with a letter wrong takes the spelling the
person approved.

Kept on this computer only, in ~/.mimic/memory.jsonl. Measured on real receipts with
`mimic extract receipts --memory` (each receipt is learned only after it is read).
"""

from __future__ import annotations

import difflib
import json
import math
import re
import tempfile
from pathlib import Path

from mimic.config import get_settings

MIN_SIMILARITY = 0.80  # cosine between supplier keys: same supplier
MAX_EXAMPLES = 3


def _letters(text) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(text or "").upper())


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def supplier_key(vendor, text: str | None) -> str:
    """What identifies who sent a document: its supplier name, and its letterhead if readable."""
    head = " ".join((text or "").split()[:40])
    return f"{vendor or ''} | {head}".strip(" |")


class SupplierMemory:
    def __init__(self, client, path: Path | None = None):
        self.client = client
        self.path = Path(path or Path(get_settings().mimic_home) / "memory.jsonl")
        self.examples: list[dict] = self._load()
        self.used = self.lookups = self.changed = 0

    @classmethod
    def fresh(cls, client) -> SupplierMemory:
        """An empty memory, for benchmarks (nothing from earlier runs)."""
        return cls(client, Path(tempfile.mkdtemp()) / "memory.jsonl")

    def _load(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out

    def _embed(self, text: str) -> list[float] | None:
        try:
            return self.client.embed([text])[0]
        except Exception:  # noqa: BLE001 - no embedding model: memory is simply off
            return None

    def learn(self, document, values: dict, extraction=None, text: str | None = None) -> bool:
        """Keep an approved invoice: its final values and what the reader got wrong."""
        if text is None and document is not None:
            from mimic.extract import load_text

            try:
                text = load_text(Path(document))
            except Exception:  # noqa: BLE001
                text = None
        vendor = next(
            (v for k, v in values.items() if re.search(r"vendor|supplier|company", k, re.I)), None
        )
        vector = self._embed(supplier_key(vendor, text))
        if vector is None:
            return False
        read = extraction.inputs() if extraction is not None else {}
        corrected = sorted(k for k, v in values.items() if k in read and str(read[k]) != str(v))
        example = {"document": Path(str(document)).name if document else "", "vendor": vendor,
                   "values": {k: v for k, v in values.items() if v not in (None, "")},
                   "corrected": corrected, "embedding": vector}  # fmt: skip
        self.examples.append(example)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(example) + "\n")
        return True

    def recall(self, vendor, text: str | None, k: int = MAX_EXAMPLES) -> list[dict]:
        """The closest past invoices of the same supplier, best first."""
        if not self.examples:
            return []
        self.lookups += 1
        vector = self._embed(supplier_key(vendor, text))
        if vector is None:
            return []
        scored = sorted(((_cosine(vector, e["embedding"]), e) for e in self.examples),
                        key=lambda x: -x[0])  # fmt: skip
        hits = [e for score, e in scored[:k] if score >= MIN_SIMILARITY]
        self.used += bool(hits)
        return hits

    def prompt(self, examples: list[dict]) -> str:
        lines = [f"- {'; '.join(f'{k}: {v}' for k, v in e['values'].items())}" for e in examples]
        return (
            "\n\nEarlier documents from what looks like the same supplier, as a person "
            "approved them:\n" + "\n".join(lines) + "\nUse them to know how this supplier writes "
            "its name and lays out its documents. Read every value from THIS document: never "
            "copy an amount, a date or a number from these examples."
        )

    def approved_name(self, read, examples: list[dict]) -> str | None:
        """The supplier name as the person approved it, when the reading is a near miss."""
        a = _letters(read)
        if not a:
            return None
        for e in examples:
            b = _letters(e.get("vendor"))
            if b and a != b and difflib.SequenceMatcher(None, a, b).ratio() >= 0.85:
                return e["vendor"]
        return None

    def stats(self) -> dict:
        return {"examples": len(self.examples), "lookups": self.lookups,
                "documents_helped": self.used, "values_changed": self.changed}  # fmt: skip
