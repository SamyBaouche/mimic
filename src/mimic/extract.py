"""Read documents (PDF, photos) and extract exactly the values a skill needs.

The skill knows its parameters (Vendor, Invoice number, Total amount...), the label each one
had on screen, an example value from the demo, and for dropdowns the allowed options.
Qwen2.5-VL reads the document with that list and answers JSON with a confidence per field.
Values are then normalised (dates -> YYYY-MM-DD, amounts -> numbers, options -> closest
allowed one). Works for any skill: invoices, business cards, forms...

    uv run python -m mimic.extract eval --docs sandbox/data/documents
"""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

import httpx
from PIL import Image

from mimic.skills import Skill

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
TEXT_DOC_TYPES = {".xlsx", ".csv", ".txt", ".html", ".htm"}  # invoices without a picture
DOC_TYPES = IMAGE_TYPES | {".pdf"} | TEXT_DOC_TYPES
LOW_CONFIDENCE = 0.6

SYSTEM = (
    "You read business documents (invoices, receipts, forms, cards) and extract the requested "
    "fields precisely. Copy values exactly as written. Answer only JSON."
)


# ---------------------------------------------------------------- documents → images


def pages_to_read(n: int) -> list[int]:
    """All pages of a short document; for a long one the first two and the last, where
    invoices print the vendor and number (top) and the totals (end)."""
    return list(range(n)) if n <= 3 else [0, 1, n - 1]


def load_pages(path: Path, scale: float = 2.0) -> list[bytes]:
    """PNG bytes for the pages to read (PDF) or the image itself; none for text documents."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        # render() applies the page's own /Rotate, so scanned pages saved sideways come out right
        return [_png(pdf[i].render(scale=scale).to_pil().convert("RGB"))
                for i in pages_to_read(len(pdf))]  # fmt: skip
    if suffix in IMAGE_TYPES:
        from PIL import ImageOps

        # Phone photos are often stored sideways with an EXIF "rotate me" tag: apply it.
        img = Image.open(path)
        frames = []  # a scanned TIFF can hold several pages
        for i in pages_to_read(getattr(img, "n_frames", 1)):
            img.seek(i)
            frames.append(_png(ImageOps.exif_transpose(img.copy()).convert("RGB")))
        return frames
    if suffix in TEXT_DOC_TYPES:
        return []
    raise ValueError(f"Unsupported document type: {path.suffix}")


# "Hydro Services billing team", "Acme Inc. - Accounts Receivable": the company, not the desk.
_DESK = re.compile(
    r"[\s,\-–]+(billing|accounts?\s+receivable|accounting|invoicing|customer\s+service|support)"
    r"(\s+(team|department|dept\.?|desk))?\s*$",
    re.I,
)


# "99 SPEED MART S/B (519537-X)", "TEO HENG STATIONERY (001451637-M) NO. 53, JALAN...": a company
# registration number ends the name; what follows it is the address.
_REGISTRATION = re.compile(
    r"[\s,]*\(?\s*(?:"  # "Co. No. 113825-W", then "(519537-X)"
    r"co(?:mpany)?\.?\s*(?:no|reg(?:istration)?)\.?\s*:?\s*[A-Z]?\d{4,}(?:-?\s?[A-Z]\b)?"
    r"|[A-Z]?\d{5,}-?\s?[A-Z]\b"  # (519537-X)
    r")\s*\)?",
    re.I,
)


def clean_vendor(name: str) -> str:
    m = _REGISTRATION.search(name)
    if m and m.start() >= 3:
        name = name[: m.start()]
    return _DESK.sub("", name).strip(" ,-") or name


def stack_pages(pages: list[bytes], width: int = 1100) -> bytes:
    """Several pages as one tall picture, for models that read a single image."""
    imgs = []
    for data in pages:
        img = Image.open(io.BytesIO(data)).convert("RGB")
        imgs.append(img.resize((width, max(1, round(img.height * width / img.width)))))
    out = Image.new("RGB", (width, sum(i.height for i in imgs)), "white")
    y = 0
    for img in imgs:
        out.paste(img, (0, y))
        y += img.height
    return _png(out, max_side=3000)


def _png(img: Image.Image, max_side: int = 1600) -> bytes:
    img.thumbnail((max_side, max_side))
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def load_text(path: Path) -> str | None:
    """The text of the document: a PDF's text layer, a spreadsheet's cells, an email body.
    None for images and scanned PDFs, which only have pixels."""
    suffix = path.suffix.lower()
    if suffix in TEXT_DOC_TYPES:
        return _text_document(path) or None
    if suffix != ".pdf":
        return None
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    text = "\n".join(pdf[i].get_textpage().get_text_range() for i in range(len(pdf)))
    return text if text.strip() else None


def _text_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        from openpyxl import load_workbook

        wb = load_workbook(path, read_only=True, data_only=True)
        rows = []
        for ws in wb.worksheets:
            for row in ws.iter_rows(values_only=True):
                cells = [f"{c:.2f}" if isinstance(c, float) else str(c)
                         for c in row if c not in (None, "")]  # fmt: skip
                if cells:
                    rows.append(" | ".join(cells))
        return "\n".join(rows)
    raw = path.read_text(encoding="utf-8", errors="replace")
    if suffix in {".html", ".htm"}:
        import html as html_lib

        raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
        raw = re.sub(r"(?i)<br\s*/?>|</(p|div|tr|li|h\d)>", "\n", raw)
        raw = html_lib.unescape(re.sub(r"<[^>]+>", " ", raw))
        raw = "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines())
    return raw.strip()


def list_documents(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in DOC_TYPES)


# ---------------------------------------------------------------- what to extract


@dataclass
class FieldSpec:
    parameter: str
    label: str
    kind: str  # text | number | date | option
    example: str | None = None
    options: list[str] = field(default_factory=list)

    def is_vendor(self) -> bool:
        return self.kind == "text" and bool(
            re.search(
                r"vendor|supplier|fournisseur|merchant|company",
                f"{self.parameter} {self.label}",
                re.I,
            )
        )

    def is_total(self) -> bool:
        return self.kind == "number" and bool(
            re.search(r"total|amount|montant|due|balance", f"{self.parameter} {self.label}", re.I)
        )

    def describe(self) -> str:
        # The model only COPIES what is printed; deterministic code converts formats.
        number = "copy the amount exactly as printed, with its symbols and separators"
        if self.is_total():
            number += (
                "; if the document shows a subtotal, taxes (GST/TPS, QST/TVQ, HST, VAT) and a "
                "total, give the final total to pay, taxes included"
            )
        hint = {
            "number": number,
            "date": "copy the date exactly as printed, do not convert it",
            "option": f"exactly one of: {', '.join(self.options)}; choose from what was bought "
            "(the line items) and who sold it",
            "text": "copy the text exactly as printed",
        }[self.kind]
        example = f" (example: {self.example})" if self.example and self.kind != "option" else ""
        return f"- {self.parameter}: the '{self.label}'{example}; {hint}"


def field_specs(skill: Skill, options: dict[str, list[str]] | None = None) -> list[FieldSpec]:
    """What the skill needs, derived from the demonstration."""
    options = options or {}
    specs = []
    for step in skill.steps:
        if not step.parameter or step.secret or step.action == "upload":
            continue  # uploads get the document itself; secrets never come from a document
        el = step.element
        if step.action == "select":
            kind = "option"
        elif step.action == "choose":
            kind = "option"
            options = {**options, step.parameter: options.get(step.parameter) or el.options}
        elif step.action == "check":
            kind = "option"
            options = {**options, step.parameter: ["yes", "no"]}
        elif el.type == "number":
            kind = "number"
        elif el.type == "date":
            kind = "date"
        else:
            kind = "text"
        specs.append(
            FieldSpec(
                parameter=step.parameter,
                label=el.label or el.name or step.parameter,
                kind=kind,
                example=step.value,
                options=options.get(step.parameter, []),
            )
        )
    return specs


def schema_for(specs: list[FieldSpec]) -> dict:
    props = {}
    for s in specs:
        # A cap: small models otherwise copy the whole letterhead into "vendor" until the
        # answer is cut off (seen with qwen2.5vl:3b on receipts).
        value = {"type": ["string", "null"], "maxLength": 120}
        if s.kind == "option" and s.options:
            value = {"type": ["string", "null"], "enum": [*s.options, None]}
        props[s.parameter] = {
            "type": "object",
            "properties": {
                "value": value,
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["value", "confidence"],
            "additionalProperties": False,
        }
    return {"type": "object", "properties": props, "required": [s.parameter for s in specs],
            "additionalProperties": False}  # fmt: skip


def schema_problems(answer, schema: dict) -> list[str]:
    """Where an answer breaks the schema it was asked for (Ollama constrains decoding, but not
    every model or version honours every keyword). Each problem is repaired by _parse: a missing
    or invalid value becomes empty and is checked by a person."""
    if not isinstance(answer, dict):
        return ["not an object"]
    out = []
    props = schema.get("properties") or {}
    out += [f"missing {k}" for k in schema.get("required", []) if k not in answer]
    out += [f"extra {k}" for k in answer if props and k not in props]
    for key, rule in props.items():
        item = answer.get(key)
        if key not in answer:
            continue
        if not isinstance(item, dict) or "value" not in item:
            out.append(f"{key}: not {{value, confidence}}")
            continue
        enum = rule.get("properties", {}).get("value", {}).get("enum")
        if enum is not None and item["value"] not in enum:
            out.append(f"{key}: {item['value']!r} is not one of the choices")
        conf = item.get("confidence")
        if not isinstance(conf, int | float) or isinstance(conf, bool) or not 0 <= conf <= 1:
            out.append(f"{key}: confidence {conf!r}")
    return out


# ---------------------------------------------------------------- normalisation

_DATE_FORMATS = [
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y.%m.%d",
    "%Y%m%d",  # 20180304, printed by some tills
    "%d%m%Y",  # 25032018
    "%d/%b/%Y",  # 02/JAN/2017
    "%d/%b/%y",
    "%B %d, %Y",
    "%b %d, %Y",
    "%B %d %Y",
    "%b %d %Y",
    "%d %B %Y",
    "%d %b %Y",
    "%d-%b-%Y",
    "%d %B %y",
    "%d %b %y",  # 28 MAR 18
    "%d-%b-%y",
    "%b %d, %y",
]
# 22/02/2026, 22-02-26, 22.02.2026: day and month in either order, 2- or 4-digit year
_NUMERIC_DATE = re.compile(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{4}|\d{2})$")
_MONTHS_FR = {
    "janv": "Jan", "janvier": "Jan", "févr": "Feb", "fevr": "Feb", "février": "Feb",
    "fevrier": "Feb", "mars": "Mar", "avr": "Apr", "avril": "Apr", "mai": "May", "juin": "Jun",
    "juil": "Jul", "juillet": "Jul", "août": "Aug", "aout": "Aug", "sept": "Sep",
    "septembre": "Sep", "oct": "Oct", "octobre": "Oct", "nov": "Nov", "novembre": "Nov",
    "déc": "Dec", "dec": "Dec", "décembre": "Dec", "decembre": "Dec",
}  # fmt: skip


def _year(text: str) -> int:
    year = int(text)
    return year + 2000 if year < 100 else year  # receipts and invoices: this century


def date_is_ambiguous(text: str) -> bool:
    """'04/12/2026' could be April 12 or December 4: a human should confirm."""
    m = _NUMERIC_DATE.match(_drop_time(text))
    return bool(m) and int(m[1]) <= 12 and int(m[2]) <= 12 and m[1] != m[2]


def _drop_time(text: str) -> str:
    text = text.strip().strip("()[]").strip()
    text = re.sub(r"\s+\d{1,2}:\d{2}(:\d{2})?(\s*[ap]\.?m\.?)?$", "", text.strip(), flags=re.I)
    return re.sub(r"\s+", " ", text)


def normalize_date(text: str, day_first: bool = True) -> str | None:
    """Day-first by default for numeric dates (Canada, Europe); ambiguity is flagged apart."""
    text = _drop_time(text)
    m = _NUMERIC_DATE.match(text)
    if m:
        a, b, year = int(m[1]), int(m[2]), _year(m[3])
        if a > 12:  # 22/02/2026: only day-first makes sense
            day, month = a, b
        elif b > 12:  # 02/22/2026: only month-first makes sense
            day, month = b, a
        else:  # both possible: follow the convention, the ambiguity is flagged elsewhere
            day, month = (a, b) if day_first else (b, a)
        try:
            return datetime(year, month, day).date().isoformat()
        except ValueError:
            return None
    english = " ".join(_MONTHS_FR.get(w.lower().rstrip("."), w) for w in text.split())
    for candidate in dict.fromkeys([text, english, english.title()]):
        for fmt in _DATE_FORMATS:
            try:
                return datetime.strptime(candidate, fmt).date().isoformat()
            except ValueError:
                continue
    return None


_AMOUNT = re.compile(
    r"[-$€£]?\s?\d{1,3}(?:[ ,.\u00a0\u202f]\d{3})*(?:[.,]\d{2})\s?[$€£]?|\d+[.,]\d{2}"
)
_TOTAL_LINE = re.compile(
    r"\b(grand total|total due|amount due|balance due|total to pay|total|montant (?:total|dû|du|"
    r"à payer|a payer)|total à payer|net à payer|à payer)\b",
    re.I,
)
_NOT_FINAL = re.compile(
    r"sub-?total|sous-?total|before tax|avant tax|hors tax|excl|\bHT\b|\b(tax|taxe|tps|tvq|"
    r"gst|qst|hst|vat|tva|tip|pourboire|discount|rabais|change|monnaie|cash|paid|payé|items?)\b",
    re.I,
)
_TAX_INCLUDED = re.compile(r"\bincl|including|\bTTC\b|taxes? incluses?|with tax", re.I)


def final_total(text: str) -> tuple[str | None, set[str]]:
    """The final amount to pay printed on the document, and the amounts printed on subtotal
    or tax lines. Totals are what invoices print last and largest on their "Total" lines."""
    finals, partial = [], set()
    lines = text.splitlines()
    for i, line in enumerate(lines):
        amounts = [a for a in (normalize_number(m) for m in _AMOUNT.findall(line)) if a]
        if not amounts:
            continue
        total_line = _TOTAL_LINE.search(line) or (i and _TOTAL_LINE.fullmatch(lines[i - 1].strip()))
        if total_line and _TAX_INCLUDED.search(line):
            finals.extend(amounts)  # "Total incl. GST 24.00"
        elif _NOT_FINAL.search(line):
            partial.update(amounts)
        elif total_line:
            finals.extend(amounts)
    if not finals:
        return None, partial
    return max(finals, key=float), partial


def normalize_number(text: str) -> str | None:
    """'$1,234.56', '1 234,56 $', '1.234,56 €', '1234.5' -> '1234.56'-style string."""
    s = re.sub(r"[^\d,.\-]", "", text.replace(" ", " ").replace(" ", ""))
    if not re.search(r"\d", s):
        return None
    if "," in s and "." in s:
        # the last separator is the decimal one
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        head, _, tail = s.rpartition(",")
        s = s.replace(",", ".") if len(tail) in (1, 2) else s.replace(",", "")
    try:
        value = float(s)
    except ValueError:
        return None
    return f"{value:.2f}".rstrip("0").rstrip(".") if value != int(value) else str(int(value))


def closest_option(text: str, options: list[str]) -> tuple[str | None, float]:
    if not options:
        return text, 1.0
    scored = [(SequenceMatcher(None, text.lower(), o.lower()).ratio(), o) for o in options]
    score, best = max(scored)
    return (best, score) if score >= 0.6 else (None, score)


@dataclass
class Extracted:
    value: str | None
    confidence: float
    raw: str | None = None
    note: str = ""


# "No. INV-1", "Ref # INV-1", "Facture n° INV-1": the label printed before an identifier.
_LABEL = re.compile(
    r"^\s*(?:(?:invoice|facture|bill|receipt|re[çc]u|order|commande)\s+)?"
    r"(?:no|n[°o]|num(?:ber|[ée]ro)?|ref(?:erence)?|r[ée]f(?:[ée]rence)?|#)(?![a-zà-ÿ])"
    r"\s*[.:#]?\s*",
    re.IGNORECASE,
)


# "Invoice INV-20260005": the word printed before the number, alone.
_WORD_LABEL = re.compile(r"^\s*(?:invoice|facture|bill|receipt|re[çc]u)\s*[.:#]?\s+(?=\S*\d)", re.I)


def strip_label(raw: str, example: str | None) -> str:
    """Drop a printed label before an identifier, unless the demo value had one too."""
    if not any(c.isdigit() for c in raw):
        return raw
    if example and (_LABEL.match(example) or _WORD_LABEL.match(example)):
        return raw
    cleaned = _LABEL.sub("", raw, count=1).strip()
    cleaned = _WORD_LABEL.sub("", cleaned or raw, count=1).strip()
    return cleaned or raw


def normalize(spec: FieldSpec, raw: str | None, confidence: float) -> Extracted:
    if raw is None or str(raw).strip() == "":
        return Extracted(None, 0.0, raw, "not found")
    raw = str(raw).strip()
    if spec.kind == "date":
        value = normalize_date(raw)
        if value is None:
            return Extracted(None, 0.0, raw, "bad date")
        if date_is_ambiguous(raw):
            return Extracted(value, min(confidence, 0.5), raw, f"ambiguous date '{raw}'")
        return Extracted(value, confidence, raw)
    if spec.kind == "number":
        value = normalize_number(raw)
        return Extracted(value, confidence if value else 0.0, raw, "" if value else "bad number")
    if spec.kind == "option":
        value, score = closest_option(raw, spec.options)
        if value is None:
            return Extracted(None, 0.0, raw, "not an allowed option")
        return Extracted(value, min(confidence, score), raw, "" if value == raw else "mapped")
    value = strip_label(raw, spec.example)
    return Extracted(value, confidence, raw, "" if value == raw else "label removed")


# ---------------------------------------------------------------- extraction


_NUMBER_TOKEN = re.compile(r"\d[\d\s.,]*\d|\d")


def grounded(spec: FieldSpec, ex: Extracted, text: str) -> bool:
    """Does what the model read actually appear in the document's own text?"""
    if ex.value is None or spec.kind == "option":
        return True  # nothing to check / categories are often inferred
    flat = " ".join(text.lower().split())
    if spec.kind == "number":
        numbers = {
            normalize_number(t) for line in text.splitlines() for t in _NUMBER_TOKEN.findall(line)
        }
        return ex.value in numbers
    # Whole words only: "INV-2026000" must not pass because "INV-20260000" is printed.
    # Dates are searched as printed (22/02/2026), text as cleaned (without "No.").
    printed = ex.raw if spec.kind == "date" else ex.value
    value = " ".join(str(printed).lower().split())
    pattern = r"(?<![a-z0-9])" + re.escape(value) + r"(?![a-z0-9])"
    return re.search(pattern, flat) is not None


def invented(ex: Extracted, text: str) -> bool:
    """A text value whose words are mostly absent from the document: made up, not misread."""
    if ex.value is None:
        return False
    words = [w for w in re.findall(r"[a-z0-9]+", str(ex.value).lower()) if len(w) >= 3]
    if not words:
        return False
    if _squash(ex.value) and _squash(ex.value) in _squash(text):
        return False  # printed, only spaced differently ("RIDE CO" for "RIDECO")
    present = set(re.findall(r"[a-z0-9]+", text.lower()))
    return sum(w in present for w in words) / len(words) < 0.5


def _squash(value) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def as_printed(value: str, text: str) -> str | None:
    """The document's own spelling of a value read with different spaces or punctuation."""
    target = _squash(value)
    if not target:
        return None
    spans = _spans(text)
    exact = [span for span in spans if _squash(span) == target]
    if exact:
        return exact[0]
    if len(target) < 4:
        return None
    # A letter or two misread ("RIDEKO" for "RIDECO"): the one printed span clearly closest.
    scored = sorted(
        ((SequenceMatcher(None, target, _squash(span)).ratio(), span) for span in spans),
        reverse=True,
    )
    if scored and scored[0][0] >= 0.8 and (len(scored) == 1 or scored[1][0] < scored[0][0]):
        return scored[0][1]
    return None


def _spans(text: str, longest: int = 4) -> list[str]:
    out = []
    for line in text.splitlines():
        words = line.split()
        for i in range(len(words)):
            for j in range(i + 1, min(i + longest, len(words)) + 1):
                out.append(" ".join(words[i:j]))
    return out


_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-_/.]*[A-Za-z0-9]")


def repair_from_text(value: str, text: str) -> str | None:
    """An identifier misread by a digit or two: the one printed token that is clearly it."""
    import difflib

    if not any(c.isdigit() for c in value):
        return None
    scored = []
    for token in set(_TOKEN.findall(text)):
        if token[:3].lower() != value[:3].lower() or not any(c.isdigit() for c in token):
            continue
        ratio = difflib.SequenceMatcher(None, value.lower(), token.lower()).ratio()
        if ratio >= 0.85:
            scored.append((ratio, token))
    scored.sort(reverse=True)
    if not scored or (len(scored) > 1 and scored[1][0] == scored[0][0]):
        return None  # nothing close, or two equally close: do not guess
    return scored[0][1]


@dataclass
class Extraction:
    document: str
    fields: dict[str, Extracted]
    seconds: float
    source: str = "image"  # text-layer (digital PDF) | image (scan, photo) | text (Excel, email)
    risk: dict[str, float] = field(default_factory=dict)  # chance each value is wrong (checker)
    threshold: float | None = None  # the checker's: above it, a person checks the value

    def inputs(self) -> dict:
        return {k: v.value for k, v in self.fields.items()}

    def uncertain(self) -> list[str]:
        if self.risk and self.threshold is not None:  # the trained checker decides
            return [k for k, v in self.fields.items()
                    if v.value is None or self.risk.get(k, 0.0) >= self.threshold]  # fmt: skip
        return [
            k for k, v in self.fields.items() if v.value is None or v.confidence < LOW_CONFIDENCE
        ]


def _parse(answer: dict, spec: FieldSpec) -> Extracted:
    item = answer.get(spec.parameter) or {}
    raw = item.get("value") if isinstance(item, dict) else item
    try:
        conf = float(item.get("confidence", 0.5)) if isinstance(item, dict) else 0.5
    except (TypeError, ValueError):
        conf = 0.5
    return normalize(spec, raw, max(0.0, min(conf, 1.0)))


def agree(spec: FieldSpec, a: Extracted, b: Extracted) -> bool:
    """Do two independent readings give the same value?"""
    import difflib

    if a.value is None or b.value is None:
        return a.value == b.value
    if spec.kind == "text":
        x = re.sub(r"[^a-z0-9]", "", str(a.value).lower())
        y = re.sub(r"[^a-z0-9]", "", str(b.value).lower())
        return difflib.SequenceMatcher(None, x, y).ratio() >= 0.9
    return _same(a.value, b.value)


def _rescaled(pages: list[bytes], max_side: int) -> list[bytes]:
    out = []
    for png in pages:
        img = Image.open(io.BytesIO(png))
        out.append(_png(img, max_side))
    return out


SECOND_LOOK = (
    "Read this document again from scratch, ignoring any earlier answer. For each field, "
    "first find the exact line where it is printed, then copy it character by character. "
    "If you are not sure, say so with a low confidence.\n{fields}"
)


class DocumentExtractor:
    """Reads fields with a vision model, then checks them against the document itself:
    its text layer when there is one (digital PDFs), else a second independent reading
    (scans and photos), and flags whatever does not hold up."""

    def __init__(
        self,
        client,
        model: str,
        double_check_scans: bool | None = None,
        text_model: str | None = None,
        checker=None,
        memory=None,
    ):
        from mimic.config import get_settings

        self.client = client
        self.model = model
        self.checker = checker  # None: the trained one in production, if any
        self.memory = memory  # SupplierMemory: past approved invoices as examples
        self.history: dict = {}  # document name -> (Extraction, specs), for learning.Learner
        # Spreadsheets and emails have no picture: the text model reads them better.
        self.text_model = text_model or get_settings().planner_model or model
        if double_check_scans is None:
            double_check_scans = get_settings().double_check_scans
        self.double_check_scans = double_check_scans
        self.schema_stats = {"answers": 0, "broke_schema": 0}

    def _ask(self, prompt: str, schema: dict, pages: list[bytes]) -> dict:
        answer = self._ask_model(prompt, schema, pages)
        problems = schema_problems(answer, schema)
        stats = self.schema_stats
        stats["answers"] += 1
        stats["broke_schema"] += bool(problems)
        if problems:
            stats.setdefault("examples", [])
            if len(stats["examples"]) < 5:
                stats["examples"].append("; ".join(problems)[:200])
        return answer if isinstance(answer, dict) else {}

    def _ask_model(self, prompt: str, schema: dict, pages: list[bytes]):
        model = self.model if pages else self.text_model
        try:
            return self.client.chat_json(model, SYSTEM, prompt, schema, images=pages or None)
        except httpx.HTTPStatusError as exc:
            if len(pages) < 2 or exc.response.status_code != 400:
                raise
            # Some vision models take one picture per message: show the pages stacked.
            return self.client.chat_json(
                self.model, SYSTEM, prompt, schema, images=[stack_pages(pages)]
            )

    def extract(self, path: Path, specs: list[FieldSpec]) -> Extraction:
        t0 = time.perf_counter()
        pages = load_pages(path)
        text = load_text(path)
        source = "text-layer" if pages and text is not None else ("text" if not pages else "image")
        ex = Extraction(path.name, self._read(specs, pages, text), 0.0, source)
        self._check(ex, specs)
        doubtful = set(ex.uncertain())
        if self.memory is not None and doubtful:
            # Only what the checker doubts is read again: a confident reading is kept as is.
            out = self._with_memory(dict(ex.fields), doubtful, specs, pages, text)
            ex = Extraction(path.name, out, 0.0, source)
            self._check(ex, specs)
        ex.seconds = time.perf_counter() - t0
        self.history[path.name] = (ex, specs)  # what was read, to learn from the corrections
        if len(self.history) > 1000:
            self.history.pop(next(iter(self.history)))
        return ex

    def _with_memory(self, out: dict, doubtful: set, specs, pages, text) -> dict:
        """Read the doubtful values again, with the supplier's past approved invoices as
        worked examples. A failed second reading keeps the first."""
        vendor_spec = next((s for s in specs if s.is_vendor()), None)
        vendor = out[vendor_spec.parameter].value if vendor_spec else None
        examples = self.memory.recall(vendor, text)
        if not examples:
            return out
        try:
            again = self._read(specs, pages, text, extra=self.memory.prompt(examples))
        except Exception:  # noqa: BLE001 - the first reading still stands
            return out
        for name in doubtful:
            if name in again and again[name].value is not None:
                self.memory.changed += again[name].value != out[name].value
                out[name] = again[name]
        if vendor_spec is not None and vendor_spec.parameter in doubtful:
            got = out[vendor_spec.parameter]
            approved = self.memory.approved_name(got.value, examples)
            if approved is not None:
                out[vendor_spec.parameter] = Extracted(
                    approved, min(got.confidence, 0.8), got.raw, "spelled as approved before"
                )
        return out

    def _read(self, specs: list[FieldSpec], pages, text, extra: str = "") -> dict:
        fields = "\n".join(s.describe() for s in specs)
        prompt = (
            "Extract these fields from the document. Copy values exactly as printed, never "
            "reformat dates or amounts. Only a field with a list of choices may be inferred "
            "(for example a category from the line items): then lower the confidence. Any "
            "other field that is not printed on the document is null: never make one up.\n"
            f"{fields}\n"
            "Give each field a confidence from 0 to 1."
        )
        prompt += extra
        if not pages:  # a spreadsheet or an email body: the model reads the text itself
            prompt += f"\n\nThe document:\n{(text or '')[:15000]}"
        answer = self._ask(prompt, schema_for(specs), pages)
        second = None
        if text is None and pages and self.double_check_scans:
            # No text layer to check against: a second look, worded differently and on a
            # slightly different image, must agree with the first.
            second = self._ask(
                SECOND_LOOK.format(fields=fields), schema_for(specs), _rescaled(pages, 1200)
            )
        out = {}
        for s in specs:
            got = _parse(answer, s)
            if s.is_vendor() and got.value:
                got = Extracted(clean_vendor(str(got.value)), got.confidence, got.raw, got.note)
            if second is not None:
                other = _parse(second, s)
                if not agree(s, got, other):
                    got = Extracted(
                        got.value,
                        min(got.confidence, 0.3),
                        got.raw,
                        f"two readings disagree: {got.value!r} / {other.value!r}",
                    )
            if text is not None and s.kind == "text" and not grounded(s, got, text):
                fixed = as_printed(str(got.value), text) or repair_from_text(str(got.value), text)
                if fixed is not None:
                    got = Extracted(fixed, min(got.confidence, 0.8), got.raw, "fixed from the text")
            if text is not None and s.is_total():
                got = _prefer_final_total(got, text)
            if text is not None and s.kind == "text" and invented(got, text):
                # Not a misread: words that are nowhere in the document. Leave it empty so
                # the person types it, rather than sending something made up.
                got = Extracted(None, 0.0, got.raw, "not on the document")
            if text is not None and not grounded(s, got, text):
                # Vision read something the document's text does not contain: flag it.
                got = Extracted(
                    got.value, min(got.confidence, 0.3), got.raw, "not found in the document text"
                )
            out[s.parameter] = got
        return out

    def _check(self, ex: Extraction, specs: list[FieldSpec]) -> None:
        """Ask the trained checker which values are probably wrong (rule if never trained)."""
        from mimic.checker import default_checker, features

        if self.checker is False:  # turned off (replays, comparisons)
            return
        checker = self.checker if self.checker is not None else default_checker()
        if checker is None:
            return
        known = [s for s in specs if s.parameter in ex.fields]
        rows = [features(s, ex.fields[s.parameter], ex.source) for s in known]
        ex.risk = dict(zip([s.parameter for s in known], checker.scores(rows), strict=True))
        ex.threshold = checker.threshold
        for spec, row in zip(known, rows, strict=True):
            name, p = spec.parameter, ex.risk[spec.parameter]
            got = ex.fields[name]
            if p >= checker.threshold and got.value is not None and not got.note:
                why = "; ".join(checker.reasons(row)) or "the checker doubts it"
                note = f"may be wrong ({p:.0%}): {why}"
                ex.fields[name] = Extracted(got.value, got.confidence, got.raw, note)


# ---------------------------------------------------------------- evaluation


def _prefer_final_total(got: Extracted, text: str) -> Extracted:
    """The model sometimes copies the subtotal or a tax line; the document says which amount
    is the final total, so take that one (and say so)."""
    final, partial = final_total(text)
    if final is None or (got.value is not None and str(got.value) == final):
        return got
    if got.value is None:
        return Extracted(final, 0.6, got.raw, "total found in the document text")
    if str(got.value) in partial:
        return Extracted(final, min(got.confidence, 0.75), got.raw,
                         f"took the final total, not the subtotal or tax {got.value}")  # fmt: skip
    return got


def _same(a, b) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) < 0.005
    except (TypeError, ValueError):
        return " ".join(str(a).lower().split()) == " ".join(str(b).lower().split())


def evaluate(extractor, specs, folder: Path, mapping: dict[str, str], limit=None,
             features_to: Path | None = None) -> dict:  # fmt: skip
    """Field-level accuracy against truth.json. mapping: skill parameter -> truth field."""
    truth = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
    docs = [d for d in list_documents(folder) if d.name in truth][:limit]
    per_field = {s.parameter: [0, 0] for s in specs}
    per_layout: dict[str, list[int]] = {}
    seconds, perfect = [], 0
    flagged_wrong = flagged = wrong = 0
    failed = []
    per_doc, caught = [], []  # [name, fields right, fields], and for each wrong field: flagged?
    for doc in docs:
        failed_now = False
        begin = getattr(getattr(extractor, "client", None), "begin", None)
        if begin is not None:  # recording or replaying: answers are kept per document
            begin(doc.name)
        try:
            ex = extractor.extract(doc, specs)
        except Exception as exc:  # noqa: BLE001 - count it as wrong and keep measuring
            failed_now = True
            print(f"  ERR {doc.name:<20} could not read: {exc}")
            failed.append({"document": doc.name, "error": str(exc)[:300]})
            ex = Extraction(
                doc.name, {s.parameter: Extracted(None, 0.0, None, "error") for s in specs}, 0.0
            )
        seconds.append(ex.seconds)
        expected = truth[doc.name]
        all_ok = True
        wrong_by_field = {}
        doubtful = set(ex.uncertain())
        for param, got in ex.fields.items():
            ok = _same(got.value, expected[mapping[param]])
            wrong_by_field[param] = not ok
            per_field[param][0] += ok
            per_field[param][1] += 1
            low = got.value is None or param in doubtful
            flagged += low
            wrong += not ok
            flagged_wrong += (not ok) and low
            if not ok:
                caught.append(low)
            all_ok &= ok
        perfect += all_ok
        per_doc.append([doc.name, sum(not w for w in wrong_by_field.values()), len(wrong_by_field)])
        if features_to and not failed_now:
            from mimic.checker import log_rows

            log_rows(ex, specs, wrong_by_field, f"demo:{folder.name}", extractor.model, features_to)
        layout = expected.get("layout", "?")
        per_layout.setdefault(layout, [0, 0])
        per_layout[layout][0] += all_ok
        per_layout[layout][1] += 1
        mark = "ok " if all_ok else "ERR"
        print(f"  {mark} {doc.name:<20} {ex.seconds:5.1f}s  {ex.inputs()}")
    n = max(len(docs), 1)
    return {
        "documents": len(docs),
        "document_accuracy": round(perfect / n, 4),
        "field_accuracy_all": round(
            sum(r for _, r, _ in per_doc) / max(sum(t for *_, t in per_doc), 1), 4
        ),
        "field_accuracy": {k: round(a / max(b, 1), 4) for k, (a, b) in per_field.items()},
        "ci95": _intervals(per_doc, caught),
        "schema": dict(getattr(extractor, "schema_stats", {})),
        "per_document": per_doc,
        "by_layout": {k: round(a / max(b, 1), 4) for k, (a, b) in per_layout.items()},
        "errors_flagged_for_review": round(flagged_wrong / wrong, 4) if wrong else None,
        "fields_flagged": flagged,
        "avg_seconds_per_document": round(sum(seconds) / n, 2),
        "median_seconds_per_document": _median(seconds),
        "documents_failed": failed,
    }


def _median(values: list[float]) -> float | None:
    from mimic.receipts import _quantile

    return _quantile(values, 0.5)


def _show(report: dict) -> None:
    """The report without the per-document list, then the headline numbers with their 95% CI."""
    from mimic.stats import fmt

    print(json.dumps({k: v for k, v in report.items() if k != "per_document"}, indent=2))
    ci = report.get("ci95") or {}
    heads = (("field_accuracy_all", "Fields right"), ("document_accuracy", "Documents fully right"),
             ("errors_flagged_for_review", "Errors flagged"))  # fmt: skip
    for key, label in heads:
        if report.get(key) is not None:
            print(f"{label:<22} {fmt(report[key], ci.get(key))}")
    sc = report.get("schema") or {}
    if sc.get("answers"):
        print(f"{'Answers off-schema':<22} {sc['broke_schema']} of {sc['answers']}")


def _intervals(per_doc: list[list], caught: list[bool]) -> dict:
    """95% bootstrap intervals, resampled by document (see mimic.stats)."""
    from mimic.stats import ratio_ci, share_ci

    return {
        "field_accuracy_all": ratio_ci([r for _, r, _ in per_doc], [t for *_, t in per_doc]),
        "document_accuracy": share_ci([r == t for _, r, t in per_doc]),
        "errors_flagged_for_review": share_ci(caught),
    }


def main(argv: list[str] | None = None) -> None:
    from mimic.config import get_settings
    from mimic.llm import OllamaClient
    from mimic.mapping import map_inputs
    from mimic.store import SkillStore

    parser = argparse.ArgumentParser(description="Extract skill inputs from documents")
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="Measure extraction accuracy against truth.json")
    e.add_argument("--skill", default="enter_invoice")
    e.add_argument("--docs", type=Path, default=Path("sandbox/data/documents"))
    e.add_argument("--limit", type=int, default=None)
    e.add_argument(
        "--record",
        type=Path,
        default=None,
        help="Save the model's answers to replay them in CI (quality gate)",
    )
    r = sub.add_parser("read", help="Extract one document and print the values")
    r.add_argument("document", type=Path)
    r.add_argument("--skill", default="enter_invoice")
    rc = sub.add_parser("receipts", help="Benchmark on real scanned receipts (ICDAR 2019 SROIE)")
    rc.add_argument("--n", type=int, default=50, help="How many receipts (out of 626)")
    rc.add_argument("--cache", type=Path, default=None, help="Where to keep the downloads")
    rc.add_argument(
        "--memory",
        action="store_true",
        help="Measure the supplier memory: each receipt is learned after it is read",
    )
    sub.add_parser("checker", help="Train the model that predicts which values are wrong")
    cp = sub.add_parser("compare", help="Compare vision models on the same documents")
    cp.add_argument("--models", required=True, help="Ollama models, comma-separated")
    cp.add_argument("--skill", default="enter_invoice")
    cp.add_argument("--docs", type=Path, default=Path("sandbox/data/documents-hard"))
    cp.add_argument("--receipts", type=int, default=0, help="Also read N real scanned receipts")
    rb = sub.add_parser("robustness", help="Read the same documents blurred, tilted, dark, ...")
    rb.add_argument("--skill", default="enter_invoice")
    rb.add_argument("--docs", type=Path, default=Path("sandbox/data/documents"))
    rb.add_argument("--n", type=int, default=20, help="Documents per condition")
    rb.add_argument("--receipts", type=int, default=0, help="Use N real receipts instead")
    rb.add_argument("--levels", default="mild,strong", help="mild, strong or both")
    args = parser.parse_args(argv)

    settings = get_settings()
    from mimic.checker import DATA_PATH

    if args.cmd == "checker":
        from mimic import checker

        checker.main()
        return
    if args.cmd == "robustness" and args.receipts:
        from mimic import receipts, robustness

        items = receipts.fetch_sroie(settings.mimic_home / "datasets" / "sroie", args.receipts)
        extractor = DocumentExtractor(OllamaClient(), settings.vision_model)
        levels = tuple(x.strip() for x in args.levels.split(",") if x.strip())
        out = settings.mimic_home / "robustness" / "receipts"
        rows = robustness.run_receipts(extractor, items, out, levels)
        paths = robustness.save(rows, "receipts", settings.vision_model)
        _track_benchmark("robustness-receipts", {"receipts": args.receipts},
                         {r["condition"]: r for r in rows}, paths)  # fmt: skip
        return
    if args.cmd == "receipts":
        from mimic import receipts

        cache = args.cache or settings.mimic_home / "datasets" / "sroie"
        print(f"Downloading {args.n} real receipts into {cache} (first time only)...")
        try:
            items = receipts.fetch_sroie(cache, args.n)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise SystemExit(f"Could not download the receipts (git needed): {exc}") from None
        print(f"Reading {len(items)} receipts with {settings.vision_model}...")
        memory = None
        if args.memory:
            from mimic.memory import SupplierMemory

            memory = SupplierMemory.fresh(OllamaClient())  # starts empty: only earlier receipts
        extractor = DocumentExtractor(OllamaClient(), settings.vision_model, memory=memory)
        report, mistakes = receipts.run(extractor, items, features_to=DATA_PATH, memory=memory)
        if memory is not None:
            report["memory"] = memory.stats()
        report["model"] = settings.vision_model
        _show(report)
        Path("reports").mkdir(exist_ok=True)
        Path("reports/receipts_benchmark.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        out = receipts.write_mistakes(Path("reports/receipts_mistakes.csv"), mistakes)
        print(f"Every mistake, for analysis: {out}")
        _track_benchmark("sroie-receipts", {"receipts": args.n}, report,
                         [Path("reports/receipts_benchmark.json"), out])  # fmt: skip
        return
    skill = SkillStore().get(args.skill)
    if skill is None:
        raise SystemExit(f"Unknown skill '{args.skill}'.")
    options = default_options(skill)
    if any(s.action == "select" and s.parameter not in options for s in skill.steps):
        try:  # read dropdown choices from the live app (the demo app is started if needed)
            from mimic.run import collect_options

            url = skill.start_url or settings.sandbox_url
            _demo_app_running(url)
            options = collect_options(skill, url) | options
        except Exception as exc:  # noqa: BLE001
            missing = [s.parameter for s in skill.steps if s.action == "select"]
            print(
                f"  ! Could not read the choices of {', '.join(missing)} from the app "
                f"({type(exc).__name__}). Start it first (mimic sandbox): without the list of "
                f"choices, these fields cannot be measured fairly."
            )
    specs = field_specs(skill, options)
    if args.cmd == "compare":
        compare_models(args, specs, skill)
        return
    if args.cmd == "robustness":
        from mimic import robustness

        truth = json.loads((args.docs / "truth.json").read_text(encoding="utf-8"))
        mapping = map_inputs(
            skill.parameters, [k for k in next(iter(truth.values())) if k != "layout"]
        )
        extractor = DocumentExtractor(OllamaClient(), settings.vision_model)
        levels = tuple(x.strip() for x in args.levels.split(",") if x.strip())
        out = settings.mimic_home / "robustness" / "documents"
        rows = robustness.run_docs(extractor, specs, args.docs, mapping, args.n, out, levels)
        paths = robustness.save(rows, "invoices", settings.vision_model)
        _track_benchmark("robustness", {"docs": str(args.docs), "n": args.n},
                         {r["condition"]: r for r in rows}, paths)  # fmt: skip
        return
    extractor = DocumentExtractor(OllamaClient(), settings.vision_model)

    if args.cmd == "read":
        ex = extractor.extract(args.document, specs)
        for k, v in ex.fields.items():
            flag = "  <- check" if k in ex.uncertain() else ""
            print(f"{k:<18} {v.value!s:<28} conf {v.confidence:.2f}  (read: {v.raw!r}){flag}")
        print(f"{ex.seconds:.1f} s")
        return

    truth = json.loads((args.docs / "truth.json").read_text(encoding="utf-8"))
    fields = [k for k in next(iter(truth.values())) if k != "layout"]
    mapping = map_inputs(skill.parameters, fields)
    if args.record:
        from mimic.cassette import RecordingClient

        extractor.client = RecordingClient(extractor.client)
    report = evaluate(extractor, specs, args.docs, mapping, args.limit, features_to=DATA_PATH)
    if args.record:
        out = extractor.client.save(args.record, specs, mapping, report, settings.vision_model,
                                    dataset=Path(args.docs).name,
                                    double_check_scans=extractor.double_check_scans,
                                    limit=args.limit)  # fmt: skip
        print(
            f"Recorded {len(extractor.client.answers)} answers in {out}: commit it, CI replays it."
        )
    _show(report)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/extraction_evaluation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    _track_benchmark("demo-documents", {"skill": args.skill, "limit": args.limit}, report,
                     [Path("reports/extraction_evaluation.json")])  # fmt: skip


def compare_models(args, specs, skill) -> list[dict]:
    """The same documents read by each vision model: accuracy, speed, size, side by side."""
    from mimic.checker import DATA_PATH
    from mimic.config import get_settings
    from mimic.llm import OllamaClient
    from mimic.mapping import map_inputs
    from mimic.ollama_models import installed

    settings = get_settings()
    have = {m["name"]: m for m in installed()}
    names = [n.strip() for n in args.models.split(",") if n.strip()]
    missing = [n for n in names if n not in have]
    if missing:
        raise SystemExit("Not installed: " + ", ".join(missing) + ". Install with: "
                         + " && ".join(f"ollama pull {n}" for n in missing))  # fmt: skip
    truth = json.loads((args.docs / "truth.json").read_text(encoding="utf-8"))
    mapping = map_inputs(skill.parameters, [k for k in next(iter(truth.values())) if k != "layout"])
    items = []
    if args.receipts:
        from mimic import receipts

        items = receipts.fetch_sroie(settings.mimic_home / "datasets" / "sroie", args.receipts)
    from mimic.stats import fmt, paired_difference

    before = settings.vision_model
    rows, scores = [], []
    try:
        for name in names:
            settings.vision_model = name
            print(f"\n== {name} ==")
            extractor = DocumentExtractor(OllamaClient(), name)
            docs = evaluate(extractor, specs, args.docs, mapping, features_to=DATA_PATH)
            ci = docs["ci95"]["field_accuracy_all"]
            row = {"model": name, "size_gb": have[name]["size_gb"],
                   "fields_right": fmt(docs["field_accuracy_all"], ci),
                   "documents_right": docs["document_accuracy"],
                   "seconds_per_document": docs["avg_seconds_per_document"]}  # fmt: skip
            per_doc = docs["per_document"]
            if items:
                from mimic import receipts

                real, _ = receipts.run(extractor, items, features_to=DATA_PATH)
                row |= {"receipt_fields_right": fmt(real["field_accuracy_all"],
                                                    real["ci95"]["field_accuracy_all"]),
                        "seconds_per_receipt": real["avg_seconds_per_receipt"]}  # fmt: skip
                per_doc = per_doc + real["per_document"]
            scores.append([r / t for _, r, t in per_doc])
            if len(scores) > 1:  # same documents as the first model: is the difference real?
                d = paired_difference(scores[0], scores[-1])
                verdict = "real" if d and d["real"] else "could be luck"
                row["vs_" + names[0]] = f"{d['difference']:+.1%} ({verdict})" if d else "-"
            rows.append(row)
            _track_benchmark("compare", {"docs": str(args.docs), "receipts": args.receipts},
                             {**docs, "size_gb": row["size_gb"]}, [])  # fmt: skip
    finally:
        settings.vision_model = before
    head = list(dict.fromkeys(k for r in rows for k in r))
    table = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    table += ["| " + " | ".join(str(r.get(h, "")) for h in head) + " |" for r in rows]
    print("\n" + "\n".join(table))
    Path("reports").mkdir(exist_ok=True)
    Path("reports/model_comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    Path("reports/model_comparison.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print("\nSaved in reports/model_comparison.md. Choose one in the dashboard: Settings > Models.")
    return rows


def _demo_app_running(url: str) -> None:
    """The demo accounting app answers at url: start it in this process if it is ours and off."""
    from urllib.parse import urlparse

    from mimic.start import _free, _serve

    port = urlparse(url).port
    if urlparse(url).hostname not in ("localhost", "127.0.0.1") or not port or not _free(port):
        return  # not the demo app, or something already answers there
    from mimic.sandbox import app as sandbox_app

    _serve(sandbox_app.app, port)  # returns once it answers


def _track_benchmark(name: str, params: dict, report: dict, files: list[Path]) -> None:
    from mimic import tracking
    from mimic.config import get_settings

    s = get_settings()
    tracking.log_run(
        "mimic-extraction",
        f"{name} {s.vision_model}",
        {
            "benchmark": name,
            "vision_model": s.vision_model,
            "profile": s.profile_used,
            "double_check_scans": s.double_check_scans,
            **params,
        },  # fmt: skip
        report,
        files=files,
    )


def default_options(skill: Skill) -> dict[str, list[str]]:
    """Dropdown options read from the live page (see run.collect_options), cached in the skill."""
    return {
        s.parameter: s.element.options for s in skill.steps if s.parameter and s.element.options
    }


if __name__ == "__main__":
    main()
