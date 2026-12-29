"""What happened to each invoice of a run: an Excel file to keep, an email for approval,
and a line per invoice in the audit log (who approved what, when, and what they corrected).

Everything stays on this computer, under ~/.mimic:
  runs/<run id>/invoices.xlsx   one row per invoice
  audit.jsonl                   every decision, appended, never rewritten
"""

from __future__ import annotations

import getpass
import json
import platform
import re
import time
from email.message import EmailMessage
from pathlib import Path

from mimic.config import get_settings

SAFE_RUN_ID = re.compile(r"^[\w.-]{1,120}$")
STATUS = {"done": "Entered", "failed": "Failed", "skipped": "Skipped"}


def runs_dir() -> Path:
    return Path(get_settings().mimic_home) / "runs"


def excel_path(run_id: str) -> Path | None:
    if not SAFE_RUN_ID.match(run_id):
        return None
    path = runs_dir() / run_id / "invoices.xlsx"
    return path if path.exists() else None


def _user() -> str:
    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001 - no login name in some containers
        return "unknown"


class Journal:
    def __init__(self, run_id: str, form: str, home: Path | None = None):
        self.run_id, self.form = run_id, form
        self.home = Path(home or get_settings().mimic_home)
        self.items: dict[int, dict] = {}

    def note(self, index: int, document: str, values: dict, corrected=()) -> None:
        """What was decided for one invoice (values as typed, fields the person changed)."""
        self.items[index] = {
            "document": document,
            "values": {k: v for k, v in values.items() if v not in (None, "None")},
            "corrected": sorted(corrected),
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    def finish(self, rows: dict[int, dict]) -> Path | None:
        """Write the Excel file and the audit lines once every invoice has an outcome."""
        lines = []
        for i in sorted(rows):
            item = self.items.get(
                i, {"document": str(i), "values": {}, "corrected": [], "time": ""}
            )
            row = rows[i]
            item["status"] = STATUS.get(row.get("status"), row.get("status", ""))
            item["note"] = row.get("error") or ""
            lines.append(item)
        if not lines:
            return None
        self._audit(lines)
        return self._excel(lines)

    def _audit(self, lines: list[dict]) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        who, computer = _user(), platform.node()
        with (self.home / "audit.jsonl").open("a", encoding="utf-8") as f:
            for item in lines:
                entry = {"time": item["time"] or time.strftime("%Y-%m-%d %H:%M:%S"),
                         "user": who, "computer": computer, "run": self.run_id, "form": self.form,
                         "document": item["document"], "status": item["status"],
                         "values": item["values"], "corrected": item["corrected"],
                         "note": item["note"]}  # fmt: skip
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _excel(self, lines: list[dict]) -> Path:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill

        fields: list[str] = []
        for item in lines:
            fields += [k for k in item["values"] if k not in fields]
        wb = Workbook()
        ws = wb.active
        ws.title = "Invoices"
        head = ["Document", "Status", *fields, "Corrected by you", "Note"]
        ws.append(head)
        for item in lines:
            ws.append([item["document"], item["status"],
                       *[_cell(item["values"].get(f)) for f in fields],
                       ", ".join(item["corrected"]), item["note"]])  # fmt: skip
        bold, fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="16A34A")
        for cell in ws[1]:
            cell.font, cell.fill = bold, fill
        ws.freeze_panes = "A2"
        for col in ws.columns:
            width = max(len(str(c.value or "")) for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 10), 50)
        summary = wb.create_sheet("Summary")
        counts = {s: sum(1 for x in lines if x["status"] == s) for s in STATUS.values()}
        for row in [("Form", self.form), ("Date", time.strftime("%Y-%m-%d %H:%M")),
                    ("By", _user()), ("Run", self.run_id),
                    *[(k, v) for k, v in counts.items()]]:  # fmt: skip
            summary.append(row)
        out = self.home / "runs" / self.run_id / "invoices.xlsx"
        out.parent.mkdir(parents=True, exist_ok=True)
        wb.save(out)
        return out


def _cell(value):
    """Amounts as numbers, so the Excel file can add them up."""
    if isinstance(value, str) and re.fullmatch(r"-?\d+(\.\d+)?", value.strip()):
        return float(value)
    return value


def approval_email(run_id: str) -> bytes | None:
    """A draft email (.eml) with the summary and the Excel file attached. Outlook and Mail
    open it as a new message, ready to send (X-Unsent)."""
    path = excel_path(run_id)
    if path is None:
        return None
    from openpyxl import load_workbook

    ws = load_workbook(path, read_only=True)["Invoices"]
    rows = list(ws.iter_rows(values_only=True))
    head, body = rows[0], rows[1:]
    entered = [r for r in body if r[1] == "Entered"]
    amount_col = next(
        (i for i, h in enumerate(head) if re.search(r"total|amount|montant", str(h), re.I)), None
    )
    total = sum(
        r[amount_col]
        for r in entered
        if amount_col is not None and isinstance(r[amount_col], (int, float))
    )
    lines = []
    for r in body:
        amount = (
            f", {r[amount_col]:,.2f}"
            if amount_col is not None and isinstance(r[amount_col], (int, float))
            else ""
        )
        lines.append(f"- {r[0]}{amount} ({r[1].lower()})")
    msg = EmailMessage()
    msg["Subject"] = f"Invoices for approval: {len(entered)} entered ({time.strftime('%Y-%m-%d')})"
    msg["To"] = ""
    msg["X-Unsent"] = "1"
    text = "Hello,\n\nThese invoices were entered today and need your approval:\n\n" + "\n".join(
        lines
    )
    if amount_col is not None and entered:
        text += f"\n\nTotal entered: {total:,.2f}"
    text += "\n\nThe details are in the attached Excel file.\n\nThank you"
    msg.set_content(text)
    msg.add_attachment(path.read_bytes(), maintype="application",
                       subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       filename=f"invoices-{time.strftime('%Y-%m-%d')}.xlsx")  # fmt: skip
    return bytes(msg)
