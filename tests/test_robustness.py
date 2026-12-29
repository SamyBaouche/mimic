import json
from pathlib import Path

import pytest
from PIL import Image

from mimic import robustness
from mimic.extract import Extracted, Extraction, field_specs
from mimic.models import Recording
from mimic.sandbox.generate_documents import generate_documents
from mimic.skills import draft_skill

FIXTURE = Path(__file__).parent / "fixtures" / "enter_invoice.json"


def test_every_degradation_changes_the_picture():
    img = Image.new("RGB", (200, 300), "white")
    for x in range(20, 180, 10):
        for y in range(20, 280):
            img.putpixel((x, y), (0, 0, 0))
    for kind, (_, mild, strong) in robustness.CONDITIONS.items():
        for strength in (mild, strong):
            out = robustness.degrade(img, kind, strength)
            assert out.mode == "RGB"
            assert out.tobytes() != img.tobytes() or out.size != img.size, kind
    assert robustness.degrade(img, "tilt", 8).size[0] > 200  # rotated with the corners kept
    assert robustness.degrade(img, "small", 0.3).size == (60, 90)
    with pytest.raises(ValueError):
        robustness.degrade(img, "rain", 1)


def test_conditions_and_sets(tmp_path):
    names = [c[0] for c in robustness.conditions(("strong",))]
    assert names[0] == "clean" and len(names) == 1 + len(robustness.CONDITIONS)
    pics = {"a": Image.new("RGB", (50, 50), "white"), "b": Image.new("RGB", (50, 50), "gray")}
    sets = robustness.build_sets(pics, tmp_path / "out", ("mild",))
    assert set(sets) == {"clean", *(f"{k}-mild" for k in robustness.CONDITIONS)}
    assert sorted(p.name for p in sets["blur-mild"].iterdir()) == ["a.png", "b.png"]


class BlurHurts:
    """A fake reader: perfect on clean pages, loses the total on blurred ones, and flags it."""

    model = "fake"

    def __init__(self):
        self.truth = None

    def extract(self, path, specs):
        truth = json.loads((path.parent / "truth.json").read_text())[path.name]
        fields = {s.parameter: Extracted(str(truth[s.parameter]), 0.95) for s in specs}
        if path.parent.name.startswith("blur"):
            fields["total"] = Extracted(None, 0.0, None, "unreadable")
        return Extraction(path.name, fields, 0.01)


def test_robustness_on_invoices_reports_each_condition(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    docs = tmp_path / "docs"
    generate_documents(docs, n=4)
    skill = draft_skill(Recording.model_validate_json(FIXTURE.read_text()))
    specs = field_specs(skill, {})
    mapping = {p: p for p in skill.parameters}
    rows = robustness.run_docs(BlurHurts(), specs, docs, mapping, 3, tmp_path / "sets", ("mild",))
    by = {r["condition"]: r for r in rows}
    assert by["clean"]["fields_right"] == 1.0 and by["jpeg-mild"]["fields_right"] == 1.0
    assert by["blur-mild"]["fields_right"] == pytest.approx(0.8)
    assert by["blur-mild"]["errors_flagged"] == 1.0  # it got worse, and it said so
    paths = robustness.save(rows, "invoices", "fake")
    assert "| blur-mild |" in paths[1].read_text() and "-20.0%" in paths[1].read_text()
    assert paths[2].read_text().startswith("<svg")
