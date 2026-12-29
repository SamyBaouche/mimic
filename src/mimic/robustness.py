"""How reading holds up on bad documents: blur, tilt, dark, heavy compression, low resolution,
noise. The same documents are degraded on purpose, read again, and scored against the truth.

The question that matters for a person is not only "how much worse does it read" but "when it
reads worse, does it still say so": every condition also reports the share of its errors that
were flagged for review.

    mimic extract robustness --docs sandbox/data/documents --n 20
    mimic extract robustness --receipts 30
"""

from __future__ import annotations

import io
import json
import random
import shutil
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter

# name -> (what it looks like in real life, mild, strong)
CONDITIONS = {
    "blur": ("phone photo out of focus", 1.5, 3.0),
    "tilt": ("page scanned crooked (degrees)", 3, 8),
    "dark": ("photo taken in a dim room (brightness)", 0.6, 0.35),
    "jpeg": ("sent through a chat app (JPEG quality)", 25, 8),
    "small": ("tiny thumbnail (scale)", 0.5, 0.3),
    "noise": ("old fax or grainy scan (noise)", 15, 35),
}
LEVELS = ("mild", "strong")


def degrade(img: Image.Image, kind: str, strength: float, seed: int = 0) -> Image.Image:
    img = img.convert("RGB")
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(strength))
    if kind == "tilt":
        return img.rotate(strength, expand=True, fillcolor="white", resample=Image.BICUBIC)
    if kind == "dark":
        out = ImageEnhance.Brightness(img).enhance(strength)
        return ImageEnhance.Contrast(out).enhance(0.8)
    if kind == "jpeg":
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=int(strength))
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if kind == "small":
        w, h = img.size
        return img.resize((max(1, int(w * strength)), max(1, int(h * strength))), Image.BILINEAR)
    if kind == "noise":
        import numpy as np

        rng = np.random.default_rng(seed)
        arr = np.asarray(img, dtype=np.float32)
        arr = arr + rng.normal(0, strength, arr.shape)
        return Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))
    raise ValueError(f"unknown degradation {kind}")


def first_page(path: Path) -> Image.Image:
    """The document as a picture, without its text layer: every condition is read by vision."""
    from mimic.extract import load_pages

    pages = load_pages(path)
    if not pages:
        raise ValueError(f"{path.name} has no page to degrade")
    return Image.open(io.BytesIO(pages[0])).convert("RGB")


def conditions(levels=LEVELS) -> list[tuple[str, str, float | None]]:
    out = [("clean", "-", None)]
    for kind, (_, mild, strong) in CONDITIONS.items():
        for level in levels:
            out.append((kind, level, mild if level == "mild" else strong))
    return out


def build_sets(pictures: dict[str, Image.Image], out: Path, levels=LEVELS) -> dict[str, Path]:
    """One folder of PNGs per condition (same names), so every condition reads the same pages."""
    if out.exists():
        shutil.rmtree(out)
    folders = {}
    for kind, level, strength in conditions(levels):
        name = kind if strength is None else f"{kind}-{level}"
        folder = out / name
        folder.mkdir(parents=True)
        for i, (stem, img) in enumerate(pictures.items()):
            pic = img if strength is None else degrade(img, kind, strength, seed=i)
            pic.save(folder / f"{stem}.png")
        folders[name] = folder
    return folders


def pick_documents(folder: Path, n: int, seed: int = 0) -> list[Path]:
    from mimic.extract import list_documents

    truth = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
    docs = [d for d in list_documents(folder) if d.name in truth]
    random.Random(seed).shuffle(docs)
    return sorted(docs[:n])


def run_docs(extractor, specs, folder: Path, mapping: dict, n: int, out: Path,
             levels=LEVELS) -> list[dict]:  # fmt: skip
    """Demo invoices (truth.json): each condition scored with mimic.extract.evaluate."""
    from mimic.extract import evaluate

    truth = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
    docs = pick_documents(folder, n)
    pictures = {d.stem: first_page(d) for d in docs}
    rows = []
    for name, sub in build_sets(pictures, out, levels).items():
        (sub / "truth.json").write_text(
            json.dumps({f"{d.stem}.png": truth[d.name] for d in docs}), encoding="utf-8"
        )
        print(f"\n== {name} ==")
        report = evaluate(extractor, specs, sub, mapping)
        rows.append(_row(name, report))
    return rows


def run_receipts(extractor, items: list[tuple[Path, dict]], out: Path,
                 levels=LEVELS) -> list[dict]:  # fmt: skip
    """Real scanned receipts (SROIE), already pictures: degraded further."""
    from mimic import receipts

    pictures = {img.stem: Image.open(img).convert("RGB") for img, _ in items}
    truth = {img.stem: t for img, t in items}
    rows = []
    for name, sub in build_sets(pictures, out, levels).items():
        print(f"\n== {name} ==")
        report, _ = receipts.run(extractor, [(sub / f"{s}.png", truth[s]) for s in pictures])
        rows.append(_row(name, report))
    return rows


def _row(name: str, report: dict) -> dict:
    ci = report.get("ci95") or {}
    fields = ci.get("field_accuracy_all") or {}
    return {
        "condition": name,
        "fields_right": report.get("field_accuracy_all"),
        "low": fields.get("low"),
        "high": fields.get("high"),
        "documents_right": report.get("document_accuracy"),
        "errors_flagged": report.get("errors_flagged_for_review"),
        "seconds": report.get("avg_seconds_per_document", report.get("avg_seconds_per_receipt")),
    }


def table(rows: list[dict]) -> str:
    from mimic.stats import fmt

    clean = next((r["fields_right"] for r in rows if r["condition"] == "clean"), None)
    lines = [
        "| Condition | Fields right (95% CI) | vs clean | Documents fully right | Errors flagged |",
        "|:--|--:|--:|--:|--:|",
    ]
    for r in rows:
        ci = {"low": r["low"], "high": r["high"]} if r["low"] is not None else None
        drop = (
            ""
            if clean is None or r["condition"] == "clean"
            else f"{r['fields_right'] - clean:+.1%}"
        )
        flagged = "-" if r["errors_flagged"] is None else f"{r['errors_flagged']:.0%}"
        lines.append(f"| {r['condition']} | {fmt(r['fields_right'], ci)} | {drop} | "
                     f"{r['documents_right']:.0%} | {flagged} |")  # fmt: skip
    return "\n".join(lines)


def chart(rows: list[dict], title: str) -> str:
    """A small SVG bar chart (no plotting library needed), for the README."""
    bar_h, gap, left, width = 18, 8, 120, 420
    height = 40 + len(rows) * (bar_h + gap)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {left + width + 70} {height}" '
        'font-family="system-ui, sans-serif" font-size="12">',
        f'<text x="0" y="16" font-weight="600" font-size="13">{title}</text>',
    ]
    for i, r in enumerate(rows):
        y = 32 + i * (bar_h + gap)
        v = r["fields_right"] or 0.0
        color = "#16a34a" if r["condition"] == "clean" else ("#b45309" if v < 0.8 else "#4ade80")
        parts.append(f'<text x="{left - 8}" y="{y + 13}" text-anchor="end" fill="#444">'
                     f'{r["condition"]}</text>')  # fmt: skip
        parts.append(
            f'<rect x="{left}" y="{y}" width="{width}" height="{bar_h}" rx="4" fill="#eee"/>'
        )
        parts.append(f'<rect x="{left}" y="{y}" width="{width * v:.1f}" height="{bar_h}" rx="4" '
                     f'fill="{color}"/>')  # fmt: skip
        if r["low"] is not None:  # the 95% interval as a thin line
            x1, x2, mid = left + width * r["low"], left + width * r["high"], y + bar_h / 2
            parts.append(f'<line x1="{x1:.1f}" x2="{x2:.1f}" y1="{mid}" y2="{mid}" '
                         'stroke="#111" stroke-width="1.5"/>')  # fmt: skip
        parts.append(f'<text x="{left + width + 8}" y="{y + 13}">{v:.1%}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def save(rows: list[dict], name: str, model: str) -> list[Path]:
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    paths = [reports / f"robustness_{name}.json", reports / f"robustness_{name}.md",
             reports / f"robustness_{name}.svg"]  # fmt: skip
    paths[0].write_text(
        json.dumps({"model": model, "conditions": rows}, indent=2), encoding="utf-8"
    )
    md = table(rows)
    paths[1].write_text(f"Model: {model}\n\n{md}\n", encoding="utf-8")
    paths[2].write_text(
        chart(rows, f"Fields read right on degraded {name} ({model})"), encoding="utf-8"
    )
    print("\n" + md)
    print(f"\nSaved in {paths[1]} and {paths[2]}")
    return paths
