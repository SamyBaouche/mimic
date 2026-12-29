"""Never enter the same invoice twice by mistake."""

from mimic.approval import WebApprover
from mimic.ledger import Ledger, invoice_key, is_duplicate, key_field


def test_an_invoice_is_known_by_form_vendor_and_number():
    a = invoice_key("enter_invoice", {"vendor": "CloudNine SaaS", "invoice_number": "INV-1"})
    b = invoice_key("enter_invoice", {"vendor": "cloudnine saas ", "invoice_number": "inv-1"})
    assert a == b
    assert a != invoice_key(
        "request_approval", {"vendor": "CloudNine SaaS", "invoice_number": "INV-1"}
    )
    # no number: vendor, date and total together
    assert invoice_key("f", {"vendor": "Hydro", "date": "2026-04-20", "total": "738.69"})
    assert invoice_key("f", {"vendor": "Hydro"}) is None  # not enough to be sure


def test_ledger_remembers_entered_invoices(tmp_path):
    key = invoice_key("enter_invoice", {"vendor": "Hydro", "invoice_number": "INV-2"})
    ledger = Ledger(tmp_path / "entered.jsonl")
    assert ledger.seen(key) is None
    ledger.add(key, "photo-hydro.jpg")
    again = Ledger(tmp_path / "entered.jsonl")  # a later run
    assert again.seen(key).startswith("already entered on ")
    assert "photo-hydro.jpg" in again.seen(key)


def test_the_same_invoice_twice_in_one_batch(tmp_path):
    ledger = Ledger(tmp_path / "entered.jsonl")
    key = invoice_key("f", {"vendor": "CloudNine", "invoice_number": "INV-3"})
    ledger.note(key, "facture.pdf")
    assert ledger.seen(key) == "same invoice as facture.pdf in this batch"


def test_a_damaged_ledger_line_does_not_block(tmp_path):
    path = tmp_path / "entered.jsonl"
    path.write_text("not json\n")
    assert Ledger(path).seen("f||x") is None


def test_the_warning_goes_on_the_invoice_number():
    assert key_field({"vendor": "A", "invoice_number": "1", "total": "2"}) == "invoice_number"
    assert is_duplicate({"total": "already entered on 2026-12-28 (a.pdf)"})
    assert not is_duplicate({"total": "low confidence 0.40"})


def test_approve_all_stops_on_a_duplicate():
    import threading
    import time

    events = []
    ap = WebApprover(events.append, poll_s=0.01)
    ap.auto = True
    render = lambda inputs: [  # noqa: E731
        {"index": 0, "action": "fill", "parameter": "n", "value": "INV-1",
         "element": type("E", (), {"label": "Number", "text": "", "name": "", "selector": "#n"})()}
    ]  # fmt: skip
    out = []
    flags = {"n": "already entered on 2026-12-28 (a.pdf)"}
    t = threading.Thread(
        target=lambda: out.append(ap.review(1, 1, {"n": "INV-1"}, render, "", flags))
    )
    t.start()
    deadline = time.time() + 2
    while not events and time.time() < deadline:
        time.sleep(0.01)
    assert events and events[-1]["type"] == "review" and not out  # waits for the person
    ap.decide({"action": "skip"})
    t.join(2)
    assert out[0][0].action == "skip"
