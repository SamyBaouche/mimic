"""Invoices already entered, so the same one is never entered twice by mistake.

One line per entered document in ~/.mimic/entered.jsonl. An invoice is known by its form,
its vendor and its number (or vendor, date and total when it has no number). Only the
fields Mimic needs to recognise it are kept.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from mimic.config import get_settings

_NUMBER = re.compile(r"invoice.?(no|num|number|#|id)|facture|bill.?(no|num|number)|^ref", re.I)
_VENDOR = re.compile(r"vendor|supplier|fournisseur|company|merchant|payee", re.I)
_TOTAL = re.compile(r"total|amount|montant|due|balance", re.I)
_DATE = re.compile(r"date", re.I)


def _norm(value) -> str:
    return re.sub(r"[^a-z0-9.]", "", str(value).lower())


def _first(values: dict, pattern: re.Pattern) -> str | None:
    for name, value in values.items():
        if value not in (None, "", "None") and pattern.search(name):
            return _norm(value)
    return None


def invoice_key(skill: str, values: dict) -> str | None:
    """How this invoice is recognised, or None if it has nothing reliable to go by."""
    number = _first(values, _NUMBER)
    vendor = _first(values, _VENDOR) or ""
    if number:
        return f"{skill}|{vendor}|{number}"
    total, date = _first(values, _TOTAL), _first(values, _DATE)
    if vendor and total and date:
        return f"{skill}|{vendor}|{date}|{total}"
    return None


def key_field(values: dict) -> str | None:
    """The field a duplicate warning is shown on: the invoice number, else the vendor."""
    for pattern in (_NUMBER, _VENDOR):
        for name in values:
            if pattern.search(name):
                return name
    return next(iter(values), None)


DUPLICATE = ("already entered", "same invoice")


def is_duplicate(flags: dict | None) -> str | None:
    return next((str(v) for v in (flags or {}).values() if str(v).startswith(DUPLICATE)), None)


class Ledger:
    def __init__(self, path: Path | None = None):
        self.path = path or Path(get_settings().mimic_home) / "entered.jsonl"
        self.batch: dict[str, str] = {}  # keys seen in this run, before they are entered

    def _entries(self) -> dict[str, dict]:
        if not self.path.exists():
            return {}
        out = {}
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
                out[entry["key"]] = entry
            except (ValueError, KeyError):
                continue  # a damaged line never blocks a run
        return out

    def seen(self, key: str | None) -> str | None:
        """Why this invoice looks like a duplicate, or None."""
        if key is None:
            return None
        entry = self._entries().get(key)
        if entry:
            return f"already entered on {entry['date']} ({entry['document']})"
        if key in self.batch:
            return f"same invoice as {self.batch[key]} in this batch"
        return None

    def note(self, key: str | None, document: str) -> None:
        if key is not None:
            self.batch.setdefault(key, document)

    def add(self, key: str | None, document: str) -> None:
        if key is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"key": key, "document": document, "date": time.strftime("%Y-%m-%d")}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
