"""Supplier memory: past approved invoices of the same supplier, retrieved as examples."""

import re

from mimic.extract import DocumentExtractor, FieldSpec
from mimic.memory import SupplierMemory, supplier_key

SPECS = [FieldSpec("vendor", "Vendor", "text"), FieldSpec("total", "Total", "number")]


class FakeEmbed:
    """Vectors from the supplier name only: same supplier, same direction."""

    def embed(self, texts):
        out = []
        for t in texts:
            name = re.sub(r"[^a-z]", "", t.split("|")[0].lower())[:6]
            vec = [0.0] * 26
            for c in name:
                vec[ord(c) - 97] += 1
            out.append(vec)
        return out


class FakeVLM(FakeEmbed):
    def __init__(self, answers):
        self.answers, self.prompts = list(answers), []

    def chat_json(self, model, system, user, schema, images=None):
        self.prompts.append(user)
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


def test_the_same_supplier_is_recalled_and_another_is_not(tmp_path):
    mem = SupplierMemory(FakeEmbed(), tmp_path / "m.jsonl")
    assert mem.learn(None, {"vendor": "SANYU STATIONERY SHOP", "total": "8.70"}, text="")
    assert mem.recall("SANYU STATIONERY SHOP", None)
    assert mem.recall("GARDENIA BAKERIES", None) == []
    again = SupplierMemory(FakeEmbed(), tmp_path / "m.jsonl")  # kept on disk
    assert len(again.examples) == 1


def test_examples_go_into_the_prompt_and_amounts_are_not_copied(tmp_path):
    doc = tmp_path / "r.txt"
    doc.write_text("SANYU STATIONERY SHOP\nTOTAL 14.90\n")
    mem = SupplierMemory(FakeEmbed(), tmp_path / "m.jsonl")
    mem.learn(None, {"vendor": "SANYU STATIONERY SHOP", "total": "8.70"}, text="")
    unsure = {"vendor": {"value": "SANYU STATIONARY SHOP", "confidence": 0.4},
              "total": {"value": "14.90", "confidence": 0.9}}  # fmt: skip
    answer = {"vendor": {"value": "SANYU STATIONERY SHOP", "confidence": 0.9},
              "total": {"value": "14.90", "confidence": 0.9}}  # fmt: skip
    vlm = FakeVLM([unsure, answer])
    ex = DocumentExtractor(vlm, "m", text_model="m", memory=mem).extract(doc, SPECS)
    assert len(vlm.prompts) == 2  # read, then read again with the supplier's example
    assert "SANYU STATIONERY SHOP" in vlm.prompts[1] and "never copy an amount" in vlm.prompts[1]
    assert ex.fields["total"].value == "14.9"
    assert ex.fields["vendor"].value == "SANYU STATIONERY SHOP"  # the doubtful value, read again
    assert mem.stats()["documents_helped"] == 1


def test_a_confident_reading_is_not_read_again(tmp_path):
    doc = tmp_path / "r.txt"
    doc.write_text("MR. D.I.Y. SDN BHD\nTOTAL 3.90\n")
    mem = SupplierMemory(FakeEmbed(), tmp_path / "m.jsonl")
    mem.learn(None, {"vendor": "MR.D.I.Y.(M)SDN BHD", "total": "15.90"}, text="")  # a sister shop
    answer = {"vendor": {"value": "MR. D.I.Y. SDN BHD", "confidence": 0.95},
              "total": {"value": "3.90", "confidence": 0.95}}  # fmt: skip
    vlm = FakeVLM([answer])
    ex = DocumentExtractor(vlm, "m", text_model="m", memory=mem).extract(doc, SPECS)
    assert len(vlm.prompts) == 1  # nothing doubtful: memory not used
    assert ex.fields["vendor"].value == "MR. D.I.Y. SDN BHD"  # not renamed after the sister shop


def test_a_near_miss_name_takes_the_approved_spelling(tmp_path):
    mem = SupplierMemory(FakeEmbed(), tmp_path / "m.jsonl")
    mem.learn(None, {"vendor": "UNIHAKKA INTERNATIONAL SDN BHD"}, text="")
    hits = mem.recall("UNIHAKKA INTERNATIONAL SDN BHD", None)
    assert (
        mem.approved_name("UNIHAKA INTERNATIONAL SDN BHD", hits) == "UNIHAKKA INTERNATIONAL SDN BHD"
    )
    assert mem.approved_name("TOTALLY DIFFERENT CO", hits) is None


def test_no_embedding_model_means_no_memory(tmp_path):
    class NoEmbed:
        def embed(self, texts):
            raise OSError("model not pulled")

    mem = SupplierMemory(NoEmbed(), tmp_path / "m.jsonl")
    assert mem.learn(None, {"vendor": "Acme"}, text="") is False
    assert mem.recall("Acme", None) == []


def test_corrections_are_remembered(tmp_path):
    from mimic.extract import Extracted, Extraction

    mem = SupplierMemory(FakeEmbed(), tmp_path / "m.jsonl")
    read = Extraction(
        "a.pdf", {"vendor": Extracted("ACME", 0.9), "total": Extracted("10", 0.9)}, 1.0
    )
    mem.learn(None, {"vendor": "ACME", "total": "100"}, read, text="")
    assert mem.examples[0]["corrected"] == ["total"]
    assert supplier_key("ACME", "line one line two") == "ACME | line one line two"


def test_a_cut_off_answer_is_asked_again(monkeypatch):
    import httpx

    from mimic.llm import OllamaClient

    cut, whole = '{"vendor": {"value": "SANY', '{"vendor": {"value": "SANYU", "confidence": 1}}'
    answers = iter([cut, whole])

    def post(url, json, timeout):
        req = httpx.Request("POST", url)
        return httpx.Response(200, json={"message": {"content": next(answers)}}, request=req)

    monkeypatch.setattr(httpx, "post", post)
    assert OllamaClient("http://x").chat_json("m", "s", "u", {})["vendor"]["value"] == "SANYU"


def test_an_answer_cut_off_twice_is_a_clear_error(monkeypatch):
    import httpx
    import pytest

    from mimic.llm import OllamaClient

    def post(url, json, timeout):
        req = httpx.Request("POST", url)
        return httpx.Response(200, json={"message": {"content": '{"a": "bro'}}, request=req)

    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(ValueError, match="cut off"):
        OllamaClient("http://x").chat_json("m", "s", "u", {})


def test_a_looping_model_gets_one_more_try(monkeypatch):
    import httpx

    from mimic.llm import OllamaClient

    sent = []

    def post(url, json, timeout):
        req = httpx.Request("POST", url)
        sent.append(dict(json["options"]))
        if len(sent) == 1:
            return httpx.Response(
                500, text="prediction aborted, token repeat limit reached", request=req
            )
        return httpx.Response(200, json={"message": {"content": '{"a": 1}'}}, request=req)

    monkeypatch.setattr(httpx, "post", post)
    assert OllamaClient("http://x").chat_json("m", "s", "u", {}) == {"a": 1}
    assert sent[1]["repeat_penalty"] > 1 and sent[1]["temperature"] > 0


def test_a_model_that_never_answers_gives_up_on_time(monkeypatch):
    import time

    import httpx
    import pytest

    from mimic.config import get_settings
    from mimic.llm import ModelTimeout, OllamaClient

    monkeypatch.setattr(get_settings(), "mimic_read_timeout", 0.3)
    monkeypatch.setattr(httpx, "post", lambda *a, **k: time.sleep(5))
    start = time.perf_counter()
    with pytest.raises(ModelTimeout, match="MIMIC_READ_TIMEOUT"):
        OllamaClient("http://x").chat_json("m", "s", "u", {})
    assert time.perf_counter() - start < 2
