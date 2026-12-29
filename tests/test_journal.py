"""The Excel file, the approval email and the audit log of a run."""

import json
from email import message_from_bytes

from openpyxl import load_workbook

from mimic import journal
from mimic.journal import Journal, approval_email, excel_path


def _run(tmp_path, monkeypatch):
    monkeypatch.setattr(journal, "runs_dir", lambda: tmp_path / "runs")
    jr = Journal("enter_invoice-v1-never-abc123", "enter_invoice", home=tmp_path)
    jr.note(1, "facture-cloudnine.pdf", {"Vendor": "CloudNine SaaS", "Total amount": "3196.91"})
    jr.note(2, "photo-hydro.jpg", {"Vendor": "Hydro Services", "Total amount": "738.69"},
            corrected=["Total amount"])  # fmt: skip
    jr.note(3, "facture-cloudnine.xlsx", {"Vendor": "CloudNine SaaS", "Total amount": "1022.12"})
    rows = {1: {"status": "done"}, 2: {"status": "done"},
            3: {"status": "skipped", "error": "already entered on 2026-12-28 (a.pdf)"}}  # fmt: skip
    return jr, jr.finish(rows)


def test_one_excel_row_per_invoice_with_amounts_as_numbers(tmp_path, monkeypatch):
    _, path = _run(tmp_path, monkeypatch)
    rows = list(load_workbook(path)["Invoices"].iter_rows(values_only=True))
    assert rows[0] == ("Document", "Status", "Vendor", "Total amount", "Corrected by you", "Note")
    assert rows[1][:4] == ("facture-cloudnine.pdf", "Entered", "CloudNine SaaS", 3196.91)
    assert rows[2][4] == "Total amount"
    assert rows[3][1] == "Skipped" and "already entered" in rows[3][5]


def test_every_decision_goes_to_the_audit_log(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch)
    lines = [json.loads(x) for x in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert len(lines) == 3
    assert {"time", "user", "computer", "run", "form", "document", "status"} <= set(lines[0])
    assert lines[1]["corrected"] == ["Total amount"]


def test_the_approval_email_is_a_draft_with_the_excel_attached(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch)
    msg = message_from_bytes(approval_email("enter_invoice-v1-never-abc123"))
    assert msg["X-Unsent"] == "1" and "2 entered" in msg["Subject"]
    body = (
        next(p for p in msg.walk() if p.get_content_type() == "text/plain")
        .get_payload(decode=True)
        .decode()
    )
    assert "3,935.60" in body  # the two entered invoices, not the skipped one
    assert any(p.get_filename() and p.get_filename().endswith(".xlsx") for p in msg.walk())


def test_run_ids_cannot_reach_other_files(tmp_path, monkeypatch):
    monkeypatch.setattr(journal, "runs_dir", lambda: tmp_path / "runs")
    assert excel_path("../../etc/passwd") is None
    assert approval_email("nothing-here") is None
