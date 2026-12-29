"""Thin client for the local Ollama server (chat with JSON output + embeddings)."""

from __future__ import annotations

import base64
import json

import httpx

from mimic.config import get_settings


def _check(r: httpx.Response) -> None:
    """Like raise_for_status, but with Ollama's own explanation (e.g. a model not pulled)."""
    if r.is_success:
        return
    try:
        detail = r.json().get("error") or r.text
    except ValueError:
        detail = r.text
    raise httpx.HTTPStatusError(
        f"Ollama answered {r.status_code}: {detail.strip()[:300]}", request=r.request, response=r
    )


class OllamaClient:
    def __init__(self, host: str | None = None, timeout: float = 120.0):
        settings = get_settings()
        self.host = (host or settings.ollama_host).rstrip("/")
        self.timeout = timeout

    def chat_json(
        self, model: str, system: str, user: str, schema: dict, images: list[bytes] | None = None
    ) -> dict:
        """Ask the model for a JSON answer constrained by a JSON schema (optionally with images)."""
        user_msg: dict = {"role": "user", "content": user}
        if images:
            user_msg["images"] = [base64.b64encode(img).decode() for img in images]
        r = httpx.post(
            f"{self.host}/api/chat",
            json={
                "model": model,
                "stream": False,
                "format": schema,
                "options": {"temperature": 0, "num_ctx": get_settings().ollama_num_ctx},
                "messages": [{"role": "system", "content": system}, user_msg],
            },
            timeout=self.timeout,
        )
        _check(r)
        return json.loads(r.json()["message"]["content"])

    def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        r = httpx.post(
            f"{self.host}/api/embed",
            json={"model": model or get_settings().embed_model, "input": texts},
            timeout=self.timeout,
        )
        _check(r)
        return r.json()["embeddings"]
