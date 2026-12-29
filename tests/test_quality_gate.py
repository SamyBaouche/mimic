"""Quality gate: reading accuracy may never drop below what the real models scored.

Each cassette in tests/cassettes holds real model answers recorded on a GPU
(`mimic extract eval --docs sandbox/data/documents-hard --record tests/cassettes/hard.json`).
Here the same documents are generated again and the answers replayed: everything around the
model runs for real, with no model and no GPU.
"""

import json
from pathlib import Path

import pytest

from mimic.cassette import RecordingClient, ReplayClient
from mimic.extract import DocumentExtractor, FieldSpec, evaluate
from mimic.sandbox.generate_documents import generate_documents, generate_hard_documents

CASSETTES = sorted(Path(__file__).parent.glob("cassettes/*.json"))
GENERATORS = {"documents": generate_documents, "documents-hard": generate_hard_documents}


def _replay(cassette: Path, folder: Path) -> tuple[dict, ReplayClient]:
    client = ReplayClient(cassette)
    GENERATORS[client.data["dataset"]](folder)
    extractor = DocumentExtractor(client, client.data["model"],
                                  double_check_scans=client.data["double_check_scans"],
                                  text_model=client.data["model"], checker=False)  # fmt: skip
    limit = client.data.get("limit")
    return evaluate(extractor, client.specs(), folder, client.data["mapping"], limit), client


@pytest.mark.parametrize("cassette", CASSETTES, ids=[c.stem for c in CASSETTES])
def test_reading_accuracy_never_drops(cassette, tmp_path):
    data = ReplayClient(cassette).data  # same decoding as the replay (old Windows cassettes too)
    if data.get("dataset") not in GENERATORS:
        pytest.skip(f"{cassette.name}: documents that CI cannot generate")
    report, client = _replay(cassette, tmp_path / "docs")
    recorded = data["recorded"]
    assert report["documents"] == recorded["documents"]
    assert report["document_accuracy"] >= recorded["document_accuracy"], (
        f"Reading got worse on {cassette.stem}: {report['document_accuracy']:.1%} of documents "
        f"fully right, {recorded['document_accuracy']:.1%} when recorded"
    )
    for field, accuracy in recorded["field_accuracy"].items():
        assert report["field_accuracy"][field] >= accuracy, f"{field} got worse"


def test_record_then_replay_gives_the_same_result(tmp_path):
    """The gate itself: answers recorded from a model replay to the exact same report."""
    folder = tmp_path / "docs"
    generate_hard_documents(folder, n=5)
    truth = json.loads((folder / "truth.json").read_text())
    specs = [
        FieldSpec("vendor", "Vendor", "text"),
        FieldSpec("invoice_number", "Invoice number", "text"),
        FieldSpec("total", "Total amount", "number"),
    ]
    mapping = {"vendor": "vendor", "invoice_number": "invoice_number", "total": "total"}

    class Model:
        """Answers each document's truth, with the vendor slightly off on photos."""

        recorder = None

        def chat_json(self, model, system, user, schema, images=None):
            name = self.recorder.document
            t = truth[name]
            vendor = t["vendor"] + "x" if name.endswith(".jpg") else t["vendor"]
            return {"vendor": {"value": vendor, "confidence": 0.9},
                    "invoice_number": {"value": t["invoice_number"], "confidence": 0.9},
                    "total": {"value": f"{t['total']:.2f}", "confidence": 0.9}}  # fmt: skip

    model = Model()
    recorder = RecordingClient(model)
    model.recorder = recorder

    def reader(client):
        return DocumentExtractor(
            client, "m", double_check_scans=True, text_model="m", checker=False
        )

    live = evaluate(reader(recorder), specs, folder, mapping)
    cassette = recorder.save(tmp_path / "c.json", specs, mapping, live, "m", "documents-hard", True)
    cassette.read_bytes().decode("ascii")  # same bytes on every OS, whatever the accents
    client = ReplayClient(cassette)
    replayed = evaluate(reader(client), client.specs(), folder, mapping)
    assert replayed["field_accuracy"] == live["field_accuracy"]
    assert replayed["document_accuracy"] == live["document_accuracy"]
    assert client.prompt_changed == 0


def test_a_cassette_recorded_on_windows_still_loads(tmp_path):
    from mimic.cassette import ReplayClient

    old = tmp_path / "old.json"
    old.write_bytes('{"answers": {"a#1": {"vendor": "Café Dépôt"}}}'.encode("cp1252"))
    assert ReplayClient(old).data["answers"]["a#1"]["vendor"] == "Café Dépôt"
