"""Render the synthetic invoices as realistic PDFs, to test reading documents.

Three layouts with different wording and formats, so extraction cannot rely on one template:
  classic   "Invoice No.", "Date: March 14, 2026", subtotal + tax + total
  modern    "Ref #", "Issued 14/03/2026", "Amount due 1 234,56 $"
  receipt   monospace, "No. INV-...", ISO date, "TOTAL $1,234.56"
The category never appears on the document: it must be inferred from the line items.
Ground truth stays in sandbox/data/invoices.json.
"""

from __future__ import annotations

import json
import random
from datetime import date
from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas

from mimic.sandbox.generate_invoices import generate

ITEMS = {
    "Office supplies": ["Printer paper (case)", "Toner cartridge", "Desk organizers", "Pens (box)"],
    "Software": ["Annual license", "Cloud subscription", "Support plan", "User seats"],
    "Travel": ["Flight YUL-YYZ", "Hotel night", "Airport shuttle", "Baggage fee"],
    "Utilities": ["Electricity - monthly", "Internet service", "Water service", "Phone line"],
}
ADDRESSES = ["1200 Rue Peel, Montreal, QC", "88 King St W, Toronto, ON", "45 Main St, Ottawa, ON"]
LAYOUTS = ["classic", "modern", "receipt"]


def _money_us(x: float) -> str:
    return f"${x:,.2f}"


def _money_fr(x: float) -> str:
    return f"{x:,.2f}".replace(",", " ").replace(".", ",") + " $"


def _lines(total: float, category: str, rng: random.Random) -> list[tuple[str, int, float]]:
    """Split a total into 1-3 line items that add up exactly."""
    n = rng.randint(1, 3)
    names = rng.sample(ITEMS[category], n)
    remaining = round(total, 2)
    out = []
    for i, name in enumerate(names):
        if i == n - 1:
            amount = remaining
        else:
            amount = round(remaining * rng.uniform(0.2, 0.6), 2)
        remaining = round(remaining - amount, 2)
        out.append((name, 1, amount))
    return out


def render(inv: dict, layout: str, path: Path, seed: int = 0) -> None:
    rng = random.Random(seed)
    d = date.fromisoformat(inv["date"])
    total = float(inv["total"])
    lines = _lines(total, inv["category"], rng)
    c = canvas.Canvas(str(path), pagesize=LETTER)
    w, h = LETTER

    if layout == "classic":
        c.setFont("Helvetica-Bold", 20)
        c.drawString(50, h - 70, inv["vendor"])
        c.setFont("Helvetica", 10)
        c.drawString(50, h - 88, rng.choice(ADDRESSES))
        c.setFont("Helvetica-Bold", 16)
        c.drawRightString(w - 50, h - 70, "INVOICE")
        c.setFont("Helvetica", 11)
        c.drawRightString(w - 50, h - 92, f"Invoice No.: {inv['invoice_number']}")
        c.drawRightString(w - 50, h - 108, f"Date: {d.strftime('%B %d, %Y')}")
        c.drawString(50, h - 150, "Bill to: Acme Corp, Accounts Payable")
        y = h - 200
        c.setFont("Helvetica-Bold", 11)
        c.drawString(50, y, "Description")
        c.drawRightString(w - 50, y, "Amount")
        c.setFont("Helvetica", 11)
        subtotal = round(total / 1.15, 2)
        for name, _, amount in lines:
            y -= 20
            c.drawString(50, y, name)
            c.drawRightString(w - 50, y, _money_us(round(amount / 1.15, 2)))
        y -= 35
        c.drawRightString(w - 150, y, "Subtotal")
        c.drawRightString(w - 50, y, _money_us(subtotal))
        y -= 18
        c.drawRightString(w - 150, y, "Tax (15%)")
        c.drawRightString(w - 50, y, _money_us(round(total - subtotal, 2)))
        y -= 22
        c.setFont("Helvetica-Bold", 12)
        c.drawRightString(w - 150, y, "Total")
        c.drawRightString(w - 50, y, _money_us(total))

    elif layout == "modern":
        c.setFillColorRGB(0.12, 0.23, 0.37)
        c.rect(0, h - 110, w, 110, fill=1, stroke=0)
        c.setFillColorRGB(1, 1, 1)
        c.setFont("Helvetica-Bold", 22)
        c.drawString(50, h - 60, "Bill")
        c.setFont("Helvetica", 11)
        c.drawString(50, h - 85, f"from {inv['vendor']}")
        c.setFillColorRGB(0, 0, 0)
        c.setFont("Helvetica", 11)
        c.drawString(50, h - 150, f"Ref # {inv['invoice_number']}")
        c.drawString(50, h - 168, f"Issued {d.strftime('%d/%m/%Y')}")
        c.drawString(320, h - 150, "Payment terms: Net 30")
        y = h - 220
        for name, qty, amount in lines:
            c.drawString(50, y, f"{qty} x {name}")
            c.drawRightString(w - 50, y, _money_fr(amount))
            y -= 20
        y -= 30
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, y, "Amount due")
        c.drawRightString(w - 50, y, _money_fr(total))

    else:  # receipt
        c.setFont("Courier-Bold", 14)
        c.drawCentredString(w / 2, h - 60, inv["vendor"].upper())
        c.setFont("Courier", 11)
        c.drawCentredString(w / 2, h - 78, rng.choice(ADDRESSES))
        c.drawString(150, h - 115, f"No. {inv['invoice_number']}")
        c.drawString(
            150, h - 131, f"{d.isoformat()}  {rng.randint(8, 18):02d}:{rng.randint(0, 59):02d}"
        )
        y = h - 165
        for name, _, amount in lines:
            c.drawString(150, y, name[:26])
            c.drawRightString(w - 150, y, f"{amount:,.2f}")
            y -= 16
        c.drawString(150, y - 6, "-" * 38)
        c.setFont("Courier-Bold", 12)
        c.drawString(150, y - 24, "TOTAL")
        c.drawRightString(w - 150, y - 24, _money_us(total))
        c.setFont("Courier", 10)
        c.drawCentredString(w / 2, y - 60, "Thank you for your business!")
    c.showPage()
    c.save()


def generate_documents(out_dir: Path, n: int = 50, seed: int = 42) -> list[dict]:
    """Write one PDF per invoice and a truth.json mapping file name -> expected values."""
    out_dir.mkdir(parents=True, exist_ok=True)
    invoices = generate(n, seed=seed)
    truth = {}
    for i, inv in enumerate(invoices):
        layout = LAYOUTS[i % len(LAYOUTS)]
        name = f"{inv['invoice_number']}.pdf"
        render(inv, layout, out_dir / name, seed=seed + i)
        truth[name] = {**inv, "layout": layout}
    (out_dir / "truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    return invoices


DEFAULT_FOLDER = Path("sandbox/data/documents")


def main(folder: Path = DEFAULT_FOLDER) -> Path:
    generate_documents(folder)
    print(f"Wrote 50 invoice PDFs (3 layouts) + truth.json to {folder}")
    return folder


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- harder documents

HARD_LAYOUTS = ["multipage", "quebec_tax", "rotated_photo", "spreadsheet", "email_body"]
_MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre",
         "octobre", "novembre", "décembre"]  # fmt: skip


def _quebec_split(total: float) -> tuple[float, float, float]:
    """Subtotal, GST/TPS (5 %) and QST/TVQ (9.975 %) that add up to the total."""
    sub = round(total / 1.14975, 2)
    tps = round(sub * 0.05, 2)
    return sub, tps, round(total - sub - tps, 2)


def _many_lines(total: float, category: str, rng: random.Random, n: int) -> list[tuple[str, float]]:
    weights = [rng.uniform(0.5, 1.5) for _ in range(n)]
    amounts = [round(total * w / sum(weights), 2) for w in weights]
    amounts[-1] = round(total - sum(amounts[:-1]), 2)
    return [(f"{rng.choice(ITEMS[category])} #{k + 1}", a) for k, a in enumerate(amounts)]


def _render_multipage(inv: dict, path: Path, rng: random.Random) -> None:
    """45-60 line items over two pages; the totals (with Quebec taxes) are only on page 2."""
    d = date.fromisoformat(inv["date"])
    sub, tps, tvq = _quebec_split(float(inv["total"]))
    lines = _many_lines(sub, inv["category"], rng, rng.randint(45, 60))
    c = canvas.Canvas(str(path), pagesize=LETTER)
    w, h = LETTER
    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, h - 60, inv["vendor"])
    c.setFont("Helvetica", 11)
    c.drawRightString(w - 50, h - 60, f"Invoice {inv['invoice_number']}")
    c.drawRightString(w - 50, h - 76, d.strftime("%B %d, %Y"))
    y = h - 120
    for name, amount in lines:
        if y < 70:
            c.setFont("Helvetica", 9)
            c.drawCentredString(w / 2, 40, "continued on next page")
            c.showPage()
            c.setFont("Helvetica", 11)
            y = h - 60
        c.drawString(50, y, name)
        c.drawRightString(w - 50, y, _money_us(amount))
        y -= 17
    y -= 20
    totals = [("Subtotal", sub, False), ("GST (5%)", tps, False), ("QST (9.975%)", tvq, False),
              ("Total", float(inv["total"]), True)]  # fmt: skip
    for label, value, bold in totals:
        c.setFont("Helvetica-Bold" if bold else "Helvetica", 12 if bold else 11)
        c.drawRightString(w - 150, y, label)
        c.drawRightString(w - 50, y, _money_us(value))
        y -= 18
    c.showPage()
    c.save()


def _render_quebec(inv: dict, path: Path, rng: random.Random) -> None:
    """A French invoice: 'Facture n°', '14 mars 2026', Sous-total, TPS, TVQ, Total."""
    d = date.fromisoformat(inv["date"])
    total = float(inv["total"])
    sub, tps, tvq = _quebec_split(total)
    c = canvas.Canvas(str(path), pagesize=LETTER)
    w, h = LETTER
    c.setFont("Helvetica-Bold", 20)
    c.drawString(50, h - 70, inv["vendor"])
    c.setFont("Helvetica", 10)
    c.drawString(50, h - 88, "1200 Rue Peel, Montréal (Québec)")
    c.drawString(50, h - 102, f"TPS : {rng.randint(100000000, 999999999)} RT0001")
    c.setFont("Helvetica-Bold", 16)
    c.drawRightString(w - 50, h - 70, "FACTURE")
    c.setFont("Helvetica", 11)
    c.drawRightString(w - 50, h - 92, f"Facture n° {inv['invoice_number']}")
    c.drawRightString(w - 50, h - 108, f"Date : {d.day} {_MOIS[d.month - 1]} {d.year}")
    y = h - 170
    for name, _, amount in _lines(sub, inv["category"], rng):
        c.drawString(50, y, name)
        c.drawRightString(w - 50, y, _money_fr(amount))
        y -= 20
    y -= 25
    for label, value in (("Sous-total", sub), ("TPS (5 %)", tps), ("TVQ (9,975 %)", tvq)):
        c.drawRightString(w - 150, y, label)
        c.drawRightString(w - 50, y, _money_fr(value))
        y -= 18
    c.setFont("Helvetica-Bold", 13)
    c.drawRightString(w - 150, y - 6, "Total à payer")
    c.drawRightString(w - 50, y - 6, _money_fr(total))
    c.showPage()
    c.save()


def _render_rotated_photo(inv: dict, path: Path, rng: random.Random, tmp: Path) -> None:
    """A phone photo of a paper invoice, stored sideways with an EXIF 'rotate me' tag."""
    import pypdfium2 as pdfium
    from PIL import Image, ImageFilter

    pdf_path = tmp / (path.stem + ".pdf")
    render(inv, "classic", pdf_path, seed=rng.randint(0, 10_000))
    page = pdfium.PdfDocument(str(pdf_path))[0].render(scale=1.6).to_pil().convert("RGB")
    page = page.rotate(rng.uniform(-2.5, 2.5), expand=True, fillcolor=(232, 228, 220))
    page = page.filter(ImageFilter.GaussianBlur(0.6))
    stored = page.rotate(90, expand=True)  # sideways on disk...
    exif = Image.Exif()
    exif[0x0112] = 6  # ...and the tag says "turn 90° clockwise to view"
    stored.save(path, "JPEG", quality=82, exif=exif)
    pdf_path.unlink()


def _render_spreadsheet(inv: dict, path: Path, rng: random.Random) -> None:
    from openpyxl import Workbook

    d = date.fromisoformat(inv["date"])
    total = float(inv["total"])
    sub, tps, tvq = _quebec_split(total)
    wb = Workbook()
    ws = wb.active
    ws.title = "Invoice"
    ws.append([inv["vendor"]])
    ws.append(["Invoice number", inv["invoice_number"]])
    ws.append(["Invoice date", d.strftime("%d/%m/%Y")])
    ws.append([])
    ws.append(["Description", "Qty", "Amount"])
    for name, qty, amount in _lines(sub, inv["category"], rng):
        ws.append([name, qty, amount])
    ws.append([])
    ws.append(["Subtotal", None, sub])
    ws.append(["GST", None, tps])
    ws.append(["QST", None, tvq])
    ws.append(["Total due", None, total])
    wb.save(path)


def _render_email_body(inv: dict, path: Path, rng: random.Random) -> None:
    d = date.fromisoformat(inv["date"])
    items = ", ".join(n for n, _, _ in _lines(float(inv["total"]), inv["category"], rng))
    path.write_text(
        f"Hello,\n\nPlease find below our invoice {inv['invoice_number']} dated "
        f"{d.strftime('%b %d, %Y')} for {items}.\n\n"
        f"Total due: {_money_us(float(inv['total']))} (taxes included), payable within 30 days.\n\n"
        f"Thank you,\n{inv['vendor']} billing team\n",
        encoding="utf-8",
    )


def generate_hard_documents(out_dir: Path, n: int = 30, seed: int = 7) -> list[dict]:
    """Invoices that break simple readers: two pages, French with TPS/TVQ, a sideways phone
    photo, a spreadsheet, an email with no attachment. truth.json holds the expected values."""
    import tempfile

    out_dir.mkdir(parents=True, exist_ok=True)
    invoices = generate(n, seed=seed)
    truth = {}
    with tempfile.TemporaryDirectory() as tmp:
        for i, inv in enumerate(invoices):
            layout = HARD_LAYOUTS[i % len(HARD_LAYOUTS)]
            rng = random.Random(seed * 1000 + i)
            ext = {"rotated_photo": ".jpg", "spreadsheet": ".xlsx", "email_body": ".txt"}
            name = f"{inv['invoice_number']}{ext.get(layout, '.pdf')}"
            path = out_dir / name
            if layout == "multipage":
                _render_multipage(inv, path, rng)
            elif layout == "quebec_tax":
                _render_quebec(inv, path, rng)
            elif layout == "rotated_photo":
                _render_rotated_photo(inv, path, rng, Path(tmp))
            elif layout == "spreadsheet":
                _render_spreadsheet(inv, path, rng)
            else:
                _render_email_body(inv, path, rng)
            truth[name] = {**inv, "layout": layout}
    (out_dir / "truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    return invoices
