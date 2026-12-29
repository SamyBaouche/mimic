"""Invoices that break simple readers: long, French with TPS/TVQ, sideways photos,
spreadsheets, and emails with no attachment."""

import io
import json
from pathlib import Path

import pytest
from PIL import Image

from mimic.extract import (
    DocumentExtractor,
    FieldSpec,
    final_total,
    load_pages,
    load_text,
    pages_to_read,
)
from mimic.mailbox import Email
from mimic.sandbox.generate_documents import HARD_LAYOUTS, generate_hard_documents

SPECS = [
    FieldSpec("vendor", "Vendor", "text", "Acme"),
    FieldSpec("invoice_number", "Invoice number", "text", "INV-1"),
    FieldSpec("total", "Total amount", "number", "10.00"),
]


class FakeVLM:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def chat_json(self, model, system, user, schema, images=None):
        self.calls.append({"prompt": user, "images": images})
        return self.answer


@pytest.fixture(scope="module")
def hard(tmp_path_factory):
    folder = tmp_path_factory.mktemp("hard")
    generate_hard_documents(folder, n=10)
    return folder, json.loads((folder / "truth.json").read_text())


def _by_layout(hard, layout):
    folder, truth = hard
    name = next(n for n, t in truth.items() if t["layout"] == layout)
    return folder / name, truth[name]


def test_every_hard_layout_is_generated(hard):
    _, truth = hard
    assert {t["layout"] for t in truth.values()} == set(HARD_LAYOUTS)


def test_long_documents_read_the_first_pages_and_the_last():
    assert pages_to_read(1) == [0]
    assert pages_to_read(3) == [0, 1, 2]
    assert pages_to_read(7) == [0, 1, 6]


def test_two_page_invoice_keeps_the_totals_page(hard):
    path, inv = _by_layout(hard, "multipage")
    assert len(load_pages(path)) == 2
    assert final_total(load_text(path))[0] == f"{inv['total']:.2f}".rstrip("0").rstrip(".")


def test_sideways_photo_is_read_upright(hard):
    path, _ = _by_layout(hard, "rotated_photo")
    stored = Image.open(path)
    read = Image.open(io.BytesIO(load_pages(path)[0]))
    assert stored.width > stored.height and read.height > read.width


@pytest.mark.parametrize("layout", ["spreadsheet", "email_body", "quebec_tax"])
def test_text_documents_give_their_total(hard, layout):
    path, inv = _by_layout(hard, layout)
    total, _ = final_total(load_text(path))
    assert float(total) == pytest.approx(inv["total"])


@pytest.mark.parametrize(
    "text, final, partial",
    [
        ("Subtotal $100.00\nTax (15%) $15.00\nTotal $115.00", "115", {"100", "15"}),
        (
            "Sous-total 1 000,00 $\nTPS (5 %) 50,00 $\nTVQ (9,975 %) 99,75 $\nTotal à payer "
            "1 149,75 $",
            "1149.75",
            {"1000", "50", "99.75"},
        ),  # fmt: skip
        ("TOTAL INCL. GST 24.00\nCASH 50.00\nCHANGE 26.00", "24", {"50", "26"}),
        ("Total Sales (Excluding GST) 22.65\nTotal 24.00", "24", {"22.65"}),
        ("Amount due\n1 234,56 $", "1234.56", set()),
        ("No totals here, just 12.50 of text", None, set()),
    ],
)
def test_final_total_is_the_amount_to_pay(text, final, partial):
    got, parts = final_total(text)
    assert got == final
    assert partial <= parts


def test_a_copied_subtotal_is_replaced_by_the_total(tmp_path):
    doc = tmp_path / "invoice.txt"
    doc.write_text("Acme Supply\nInvoice INV-7\nSubtotal $100.00\nGST $5.00\nTotal $105.00\n")
    vlm = FakeVLM({"vendor": {"value": "Acme Supply", "confidence": 0.9},
                   "invoice_number": {"value": "INV-7", "confidence": 0.9},
                   "total": {"value": "$100.00", "confidence": 0.9}})  # fmt: skip
    ex = DocumentExtractor(vlm, "m", double_check_scans=True).extract(doc, SPECS)
    assert ex.fields["total"].value == "105"
    assert "subtotal" in ex.fields["total"].note
    assert ex.fields["total"].confidence <= 0.75  # flagged so a person sees it


def test_text_documents_are_read_as_text_not_pictures(hard):
    path, inv = _by_layout(hard, "spreadsheet")
    vlm = FakeVLM({"vendor": {"value": inv["vendor"], "confidence": 0.9},
                   "invoice_number": {"value": inv["invoice_number"], "confidence": 0.9},
                   "total": {"value": f"{inv['total']:.2f}", "confidence": 0.9}})  # fmt: skip
    ex = DocumentExtractor(vlm, "m", double_check_scans=True).extract(path, SPECS)
    assert len(vlm.calls) == 1 and vlm.calls[0]["images"] is None  # no second "scan" look
    assert inv["invoice_number"] in vlm.calls[0]["prompt"]
    assert float(ex.fields["total"].value) == pytest.approx(inv["total"])
    assert not ex.uncertain()


def test_total_hint_only_for_amount_fields():
    assert SPECS[2].is_total() and "taxes included" in SPECS[2].describe()
    assert not SPECS[0].is_total()
    assert not FieldSpec("quantity", "Qty", "number").is_total()


def test_the_invoice_is_chosen_over_the_signature_logo(tmp_path):
    logo = tmp_path / "logo.png"
    logo.write_bytes(b"\x89PNG" + b"0" * 2000)
    pdf = tmp_path / "invoice.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    sheet = tmp_path / "invoice.xlsx"
    sheet.write_bytes(b"PK")
    mail = Email("m1", "A <a@x>", "a@x", "A", "Invoice", "", "", [logo, sheet, pdf])
    assert mail.fields()["attachment"] == str(pdf)
    assert Email("m2", "", "", "", "", "", "", [logo, sheet]).document() == sheet
    assert Email("m3", "", "", "", "", "", "", []).fields()["attachment"] == ""


def test_an_email_without_attachment_is_read_from_its_body(tmp_path):
    from mimic.workflow import Item, ReadStep, Workflow, read_documents

    class Skill:
        parameters = ["vendor", "invoice_number", "total"]
        steps = []

    seen = {}

    class Reader:
        def extract(self, path, specs):
            seen["path"] = Path(path)
            seen["text"] = Path(path).read_text()
            from mimic.extract import Extracted, Extraction

            return Extraction(path.name, {"total": Extracted("105", 0.9)}, 0.1)

    wf = Workflow.model_construct(
        name="t", for_each={"emails": "x"},
        steps=[ReadStep(read="attachment", fields_of="enter_invoice", **{"as": "invoice"})],
    )  # fmt: skip
    item = Item(
        id="m", title="t", context={"email": {"attachment": "", "body": "Total due: $105.00"}}
    )
    read_documents(item, wf, {"enter_invoice": Skill()}, Reader(), {"enter_invoice": {}})
    assert item.error is None
    assert seen["text"] == "Total due: $105.00" and seen["path"].suffix == ".txt"
    assert item.context["invoice"]["total"] == "105"


def test_a_text_field_that_is_not_on_the_document_is_left_empty(tmp_path):
    doc = tmp_path / "invoice.txt"
    doc.write_text("Acme Supply\nInvoice INV-7\nTotal $105.00\n")
    specs = [*SPECS, FieldSpec("reason", "Reason", "text", "Monthly renewal")]
    vlm = FakeVLM({"vendor": {"value": "Acme Supply", "confidence": 0.9},
                   "invoice_number": {"value": "INV-7", "confidence": 0.9},
                   "total": {"value": "$105.00", "confidence": 0.9},
                   "reason": {"value": "Quarterly office restock", "confidence": 0.6}})  # fmt: skip
    ex = DocumentExtractor(vlm, "m").extract(doc, specs)
    assert ex.fields["reason"].value is None  # made up: the person types it instead
    assert ex.fields["reason"].note == "not on the document"
    assert ex.fields["vendor"].value == "Acme Supply"  # printed: kept
    assert "never make one up" in vlm.calls[0]["prompt"]


def test_models_that_take_one_picture_get_the_pages_stacked(tmp_path):
    import httpx

    from mimic.extract import stack_pages

    page = io.BytesIO()
    Image.new("RGB", (800, 1000), "white").save(page, "PNG")
    tall = Image.open(io.BytesIO(stack_pages([page.getvalue()] * 2)))
    assert tall.height > tall.width * 1.5  # two pages, one above the other

    class OnePicture(FakeVLM):
        def chat_json(self, model, system, user, schema, images=None):
            self.calls.append({"prompt": user, "images": images})
            if images and len(images) > 1:
                req = httpx.Request("POST", "http://x/api/chat")
                raise httpx.HTTPStatusError(
                    "400", request=req, response=httpx.Response(400, request=req)
                )
            return self.answer

    doc = tmp_path / "two-pages.png"
    doc.write_bytes(page.getvalue())
    vlm = OnePicture({"vendor": {"value": None, "confidence": 0.0},
                      "invoice_number": {"value": None, "confidence": 0.0},
                      "total": {"value": None, "confidence": 0.0}})  # fmt: skip
    ex = DocumentExtractor(vlm, "m", double_check_scans=False)
    ex._ask("p", {}, [page.getvalue()] * 2)
    assert len(vlm.calls) == 2 and len(vlm.calls[1]["images"]) == 1


def test_one_unreadable_document_does_not_stop_the_measurement(hard):
    from mimic.extract import evaluate

    folder, truth = hard

    class Broken:
        model = "m"

        def extract(self, path, specs):
            raise RuntimeError("Ollama answered 400: bad image")

    mapping = {"vendor": "vendor", "invoice_number": "invoice_number", "total": "total"}
    report = evaluate(Broken(), SPECS, folder, mapping, limit=2)
    assert report["documents"] == 2 and report["document_accuracy"] == 0
    assert "bad image" in report["documents_failed"][0]["error"]


def test_ollama_errors_say_why():
    import httpx

    from mimic.llm import _check

    req = httpx.Request("POST", "http://x/api/chat")
    with pytest.raises(httpx.HTTPStatusError, match="model 'qwen' not found"):
        _check(httpx.Response(404, json={"error": "model 'qwen' not found"}, request=req))


def test_the_vendor_is_the_company_not_its_billing_desk():
    from mimic.extract import clean_vendor

    assert clean_vendor("Hydro Services billing team") == "Hydro Services"
    assert clean_vendor("Acme Inc. - Accounts Receivable") == "Acme Inc."
    assert clean_vendor("Support Systems") == "Support Systems"  # a name, not a desk
    assert clean_vendor("Billing") == "Billing"


def test_spreadsheets_and_emails_are_read_by_the_text_model(hard):
    path, inv = _by_layout(hard, "email_body")
    seen = []

    class Recorder(FakeVLM):
        def chat_json(self, model, system, user, schema, images=None):
            seen.append(model)
            return super().chat_json(model, system, user, schema, images)

    vlm = Recorder({"vendor": {"value": f"{inv['vendor']} billing team", "confidence": 0.9},
                    "invoice_number": {"value": inv["invoice_number"], "confidence": 0.9},
                    "total": {"value": f"{inv['total']:,.2f}", "confidence": 0.9}})  # fmt: skip
    ex = DocumentExtractor(vlm, "vision", text_model="text").extract(path, SPECS)
    assert seen == ["text"]
    assert ex.fields["vendor"].value == inv["vendor"]


def test_long_invoices_get_room_in_the_model_context():
    from mimic.config import get_settings

    assert get_settings().ollama_num_ctx >= 8192


def test_a_name_read_with_other_spaces_takes_the_printed_spelling(tmp_path):
    doc = tmp_path / "receipt.txt"
    doc.write_text("RIDECO\n45 Main St, Ottawa\nNo. INV-11\nTOTAL $3,528.77\n")
    vlm = FakeVLM({"vendor": {"value": "RIDE CO", "confidence": 0.9},
                   "invoice_number": {"value": "INV-11", "confidence": 0.9},
                   "total": {"value": "$3,528.77", "confidence": 0.9}})  # fmt: skip
    ex = DocumentExtractor(vlm, "m").extract(doc, SPECS)
    assert ex.fields["vendor"].value == "RIDECO"  # kept, not emptied as "made up"


def test_a_name_misread_by_a_letter_takes_the_printed_spelling(tmp_path):
    doc = tmp_path / "receipt.txt"
    doc.write_text(
        "RIDECO\n45 Main St, Ottawa, ON\nNo. INV-11\nHotel night 2,028.31\nTOTAL $3,528.77\n"
    )
    vlm = FakeVLM({"vendor": {"value": "RIDEKO", "confidence": 0.9},
                   "invoice_number": {"value": "INV-11", "confidence": 0.9},
                   "total": {"value": "$3,528.77", "confidence": 0.9}})  # fmt: skip
    ex = DocumentExtractor(vlm, "m").extract(doc, SPECS)
    assert ex.fields["vendor"].value == "RIDECO"
    assert ex.fields["vendor"].confidence <= 0.8  # corrected: still shown for a look


def test_a_made_up_name_is_not_matched_to_some_other_text(tmp_path):
    doc = tmp_path / "receipt.txt"
    doc.write_text("RIDECO\n45 Main St, Ottawa, ON\nNo. INV-11\nTOTAL $3,528.77\n")
    vlm = FakeVLM({"vendor": {"value": "Quarterly Office Restock", "confidence": 0.6},
                   "invoice_number": {"value": "INV-11", "confidence": 0.9},
                   "total": {"value": "$3,528.77", "confidence": 0.9}})  # fmt: skip
    assert DocumentExtractor(vlm, "m").extract(doc, SPECS).fields["vendor"].value is None
