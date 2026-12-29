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


class ModelTimeout(TimeoutError):
    pass


def within(seconds: float, call):
    """Run `call` but give up after `seconds` in total. httpx's timeout only limits each wait
    between two bytes, so a model that keeps answering slowly (or a stuck connection) could
    otherwise hold a document for hours."""
    import threading

    box: dict = {}

    def run():
        try:
            box["value"] = call()
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller's thread
            box["error"] = exc

    worker = threading.Thread(target=run, daemon=True, name="mimic-model-call")
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise ModelTimeout(f"The model did not answer within {seconds:.0f} s (MIMIC_READ_TIMEOUT)")
    if "error" in box:
        raise box["error"]
    return box["value"]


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
        body = {
            "model": model,
            "stream": False,
            "format": schema,
            # An answer is a few hundred tokens: a cap stops a model that starts repeating itself.
            "options": {
                "temperature": 0,
                "num_ctx": get_settings().ollama_num_ctx,
                "num_predict": 1024,
            },  # fmt: skip
            "messages": [{"role": "system", "content": system}, user_msg],
        }
        for attempt in (1, 2):
            r = within(
                get_settings().mimic_read_timeout,
                lambda: httpx.post(f"{self.host}/api/chat", json=body, timeout=self.timeout),
            )
            if attempt == 1 and r.status_code == 500 and "repeat" in r.text.lower():
                # Ollama stopped a model that was looping: one more try, nudged away from it.
                body["options"] = {**body["options"], "temperature": 0.2, "repeat_penalty": 1.15}
                continue
            _check(r)
            content = r.json()["message"]["content"]
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                if attempt == 2:
                    raise ValueError(f"The model's answer was cut off: {content[:80]!r}") from None
                body["options"] = {
                    **body["options"],
                    "temperature": 0.2,
                }  # a slightly different try
        raise AssertionError("unreachable")

    def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        r = httpx.post(
            f"{self.host}/api/embed",
            json={"model": model or get_settings().embed_model, "input": texts},
            timeout=self.timeout,
        )
        _check(r)
        return r.json()["embeddings"]
