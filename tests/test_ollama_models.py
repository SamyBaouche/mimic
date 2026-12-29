"""Choosing the Ollama models Mimic uses."""

import json

import httpx
from fastapi.testclient import TestClient

from mimic import ollama_models
from mimic.config import get_settings
from mimic.server import create_app

TAGS = {
    "models": [
        {"name": "qwen2.5vl:7b", "size": 6e9},
        {"name": "gemma3:4b", "size": 3.3e9},
        {"name": "qwen2.5:7b", "size": 4.7e9},
        {"name": "nomic-embed-text", "size": 2.7e8},
    ]
}
CAPS = {"qwen2.5vl:7b": ["completion", "vision"], "gemma3:4b": ["completion", "vision"],
        "qwen2.5:7b": ["completion", "tools"], "nomic-embed-text": ["embedding"]}  # fmt: skip


def _fake_ollama(monkeypatch, caps=True):
    def get(url, timeout):
        return httpx.Response(200, json=TAGS, request=httpx.Request("GET", url))

    def post(url, json, timeout):
        body = {"capabilities": CAPS[json["model"]]} if caps else {}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(httpx, "post", post)


def test_installed_models_say_what_they_can_do(monkeypatch):
    _fake_ollama(monkeypatch)
    models = {m["name"]: m for m in ollama_models.installed("http://x")}
    assert models["gemma3:4b"]["vision"] and not models["qwen2.5:7b"]["vision"]
    assert not models["nomic-embed-text"]["text"] and models["qwen2.5vl:7b"]["size_gb"] == 6.0


def test_older_ollama_guesses_vision_from_the_name(monkeypatch):
    _fake_ollama(monkeypatch, caps=False)
    models = {m["name"]: m for m in ollama_models.installed("http://x")}
    assert models["qwen2.5vl:7b"]["vision"] and not models["qwen2.5:7b"]["vision"]


def test_the_choice_is_kept_and_applied(monkeypatch):
    _fake_ollama(monkeypatch)
    s = get_settings()
    before = s.vision_model, s.planner_model
    try:
        client = TestClient(create_app())
        r = client.post("/api/models", json={"vision": "gemma3:4b", "text": "qwen2.5:7b"})
        assert r.status_code == 200 and s.vision_model == "gemma3:4b"
        assert json.loads(ollama_models.choice_path().read_text())["vision"] == "gemma3:4b"
        s.vision_model = "something else"
        ollama_models.apply_saved()  # next start: the saved choice comes back
        assert s.vision_model == "gemma3:4b"
        listed = client.get("/api/models").json()
        assert listed["vision"] == "gemma3:4b" and listed["ollama"]
    finally:
        s.vision_model, s.planner_model = before
        ollama_models.choice_path().unlink(missing_ok=True)


def test_a_text_model_cannot_be_the_reader_and_missing_models_are_explained(monkeypatch):
    _fake_ollama(monkeypatch)
    client = TestClient(create_app())
    r = client.post("/api/models", json={"vision": "qwen2.5:7b", "text": "qwen2.5:7b"})
    assert r.status_code == 400 and "cannot read images" in r.json()["detail"]
    r = client.post("/api/models", json={"vision": "llava:13b", "text": "qwen2.5:7b"})
    assert r.status_code == 400 and "ollama pull llava:13b" in r.json()["detail"]


def test_the_environment_still_wins(monkeypatch, tmp_path):
    s = get_settings()
    before = s.vision_model
    path = ollama_models.choice_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"vision": "gemma3:4b", "text": "qwen2.5:7b"}))
    monkeypatch.setenv("VISION_MODEL", "qwen2.5vl:3b")
    try:
        s.vision_model = "qwen2.5vl:3b"
        ollama_models.apply_saved()
        assert s.vision_model == "qwen2.5vl:3b"
    finally:
        s.vision_model = before
        path.unlink()
