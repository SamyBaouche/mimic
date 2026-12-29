"""A quality gate for reading, without a GPU: record the model's answers once, replay them in CI.

    mimic extract eval --docs sandbox/data/documents-hard --record tests/cassettes/hard.json

runs the real models and saves, per document, every answer the model gave, with the field
specs and the accuracy measured. In CI (`tests/test_quality_gate.py`), the documents are
generated again from the same seed and the answers replayed: everything Mimic does around the
model (cleaning values, checking them against the document's text, the final total, page
handling) runs for real, and the build fails if accuracy drops below what was recorded.

Answers are keyed by document and by their order within it, not by the exact prompt: a change
of wording still replays (and is counted in `prompt_changed`), so re-record when convenient.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class _PerDocument:
    def __init__(self):
        self.document, self.calls = "", 0

    def begin(self, document: str) -> None:
        self.document, self.calls = document, 0

    def _key(self) -> str:
        self.calls += 1
        return f"{self.document}#{self.calls}"


class RecordingClient(_PerDocument):
    """Passes every call to the real client and keeps the answers."""

    def __init__(self, inner):
        super().__init__()
        self.inner, self.answers = inner, {}

    def chat_json(self, model, system, user, schema, images=None):
        answer = self.inner.chat_json(model, system, user, schema, images=images)
        self.answers[self._key()] = {"prompt": _hash(user), "answer": answer}
        return answer

    def embed(self, texts, model=None):
        return self.inner.embed(texts, model) if model else self.inner.embed(texts)

    def save(self, path: Path, specs, mapping: dict, report: dict, model: str,
             dataset: str = "", double_check_scans: bool = True, limit=None) -> Path:  # fmt: skip
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"model": model, "dataset": dataset, "double_check_scans": double_check_scans,
                "limit": limit,
                "specs": [asdict(s) for s in specs], "mapping": mapping,
                "recorded": {k: report[k] for k in ("documents", "document_accuracy",
                                                    "field_accuracy")},
                "answers": self.answers}  # fmt: skip
        # ASCII only (accents escaped): the same bytes on Windows, macOS and Linux.
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")
        return path


class ReplayClient(_PerDocument):
    """Answers from a cassette; never calls a model."""

    def __init__(self, path: Path):
        super().__init__()
        raw = Path(path).read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:  # recorded by Mimic 1.2 on Windows, in the local code page
            text = raw.decode("cp1252")
        self.data = json.loads(text)
        self.prompt_changed = 0

    def chat_json(self, model, system, user, schema, images=None):
        key = self._key()
        if key not in self.data["answers"]:
            raise KeyError(f"No recorded answer for {key}: record the cassette again")
        item = self.data["answers"][key]
        self.prompt_changed += item["prompt"] != _hash(user)
        return item["answer"]

    def embed(self, texts, model=None):
        raise OSError("no embeddings in a replay")

    def specs(self):
        from mimic.extract import FieldSpec

        return [FieldSpec(**s) for s in self.data["specs"]]
