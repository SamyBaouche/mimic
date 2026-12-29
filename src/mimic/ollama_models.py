"""Which Ollama models Mimic uses, chosen by the person from the models installed.

Two roles: the vision model reads documents and screens, the text model plans, maps data and
reads spreadsheets and emails. The choice is kept in ~/.mimic/models.json and applies to the
dashboard and the CLI. VISION_MODEL / PLANNER_MODEL in the environment still win.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import httpx

from mimic.config import get_settings

# Names of families that read images, for Ollama versions that do not report capabilities.
_VISION_NAMES = re.compile(
    r"vl|vision|llava|minicpm-v|gemma3|moondream|pixtral|mistral-small3|granite3\.2-vision|qwen3-vl",
    re.I,
)
SUGGESTED = {
    "vision": ["qwen2.5vl:7b", "qwen2.5vl:3b", "gemma3:4b", "minicpm-v", "llama3.2-vision"],
    "text": ["qwen2.5:7b", "qwen2.5:3b", "llama3.2:3b", "gemma3:4b"],
}


def choice_path() -> Path:
    return Path(get_settings().mimic_home) / "models.json"


def apply_saved(settings=None) -> dict:
    """Use the models chosen in the dashboard, unless the environment sets them."""
    settings = settings or get_settings()
    path = Path(settings.mimic_home) / "models.json"
    if not path.exists():
        return {}
    try:
        choice = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    if choice.get("vision") and not os.environ.get("VISION_MODEL"):
        settings.vision_model = choice["vision"]
    if choice.get("text") and not os.environ.get("PLANNER_MODEL"):
        settings.planner_model = choice["text"]
    settings.profile_used, settings.profile_reason = "custom", "models chosen in the dashboard"
    return choice


def save_choice(vision: str, text: str) -> None:
    settings = get_settings()
    path = choice_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"vision": vision, "text": text}, indent=2), encoding="utf-8")
    settings.vision_model, settings.planner_model = vision, text
    settings.profile_used, settings.profile_reason = "custom", "models chosen in the dashboard"


def _capabilities(host: str, name: str) -> list[str]:
    try:
        r = httpx.post(f"{host}/api/show", json={"model": name}, timeout=5)
        r.raise_for_status()
        return r.json().get("capabilities") or []
    except Exception:  # noqa: BLE001 - older Ollama: guess from the name
        return []


def installed(host: str | None = None) -> list[dict]:
    """The models this Ollama has, with what each can do. Empty if Ollama does not answer."""
    host = (host or get_settings().ollama_host).rstrip("/")
    try:
        r = httpx.get(f"{host}/api/tags", timeout=4)
        r.raise_for_status()
        listed = r.json().get("models", [])
    except Exception:  # noqa: BLE001
        return []
    out = []
    for m in listed:
        name = m.get("name", "")
        caps = _capabilities(host, name)
        embedding = "embedding" in caps or "embed" in name
        vision = "vision" in caps or (not caps and bool(_VISION_NAMES.search(name)))
        out.append({"name": name, "size_gb": round(m.get("size", 0) / 1e9, 1),
                    "vision": vision and not embedding, "text": not embedding})  # fmt: skip
    return sorted(out, key=lambda m: m["name"])
