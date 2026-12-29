"""Teaching a form from the dashboard, and `mimic start` for first-time users."""

import threading

import pytest

from mimic.store import SkillStore
from mimic.teach import Teacher, check_url, skill_name


@pytest.fixture(scope="module")
def browser_ok():
    from playwright.sync_api import sync_playwright

    from mimic.recorder import launch_browser

    try:
        with sync_playwright() as p:
            launch_browser(p, headless=True).close()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"No Chromium available: {exc}")


def test_names_and_addresses_are_cleaned():
    assert skill_name("Enter invoice (QuickBooks)") == "enter_invoice_quickbooks"
    assert skill_name("  ") == "my_form"
    assert check_url("app.example.com/bills/new") == "https://app.example.com/bills/new"
    assert check_url("localhost:8001") == "http://localhost:8001"
    with pytest.raises(ValueError):
        check_url("")


def _fill_demo(page):
    page.fill("#vendor", "Bureau Plus")
    page.fill("#invoice_number", "F-1001")
    page.fill("#date", "2026-11-01")
    page.fill("#total", "418.90")
    page.select_option("#category", "Office supplies")
    page.click("#save-btn")
    page.wait_for_url("**saved=1")


def _wait(events, kind, timeout=60):
    done = threading.Event()
    for _ in range(int(timeout * 10)):
        if any(e["type"] == kind for e in events):
            return next(e for e in events if e["type"] == kind)
        done.wait(0.1)
    raise AssertionError(f"no {kind}: {[e['type'] for e in events]}")


def test_a_person_teaches_a_form_once(sandbox_server, browser_ok, monkeypatch):
    from mimic.llm import OllamaClient

    # No local model in this test, even on a machine where Ollama runs: the names below are
    # the draft's own. (With a model, the refine step may rename them, e.g. vendor_name.)
    no_model = lambda *a, **k: (_ for _ in ()).throw(OSError())  # noqa: E731
    monkeypatch.setattr(OllamaClient, "embed", no_model)
    monkeypatch.setattr(OllamaClient, "chat_json", no_model)
    events = []
    teacher = Teacher(events.append, demo=_fill_demo, headless=True)
    started = teacher.start("Enter invoice", sandbox_server)
    assert started["name"] == "enter_invoice"
    done = _wait(events, "teach_done")
    teacher.thread.join(10)
    steps = [e for e in events if e["type"] == "teach_step"]
    assert len(steps) == 6 and steps[0]["value"] == "Bureau Plus"
    assert set(done["parameters"]) == {"vendor", "invoice_number", "date", "category", "total"}
    assert SkillStore().get("enter_invoice") is not None


def test_nothing_recorded_is_explained(sandbox_server, browser_ok):
    events = []
    teacher = Teacher(events.append, demo=lambda page: None, headless=True)
    teacher.start("empty", sandbox_server)
    failed = _wait(events, "teach_failed")
    assert "Nothing was recorded" in failed["message"]


def test_an_unreachable_address_is_explained(browser_ok):
    events = []
    teacher = Teacher(events.append, headless=True)
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]  # closed again: nothing listens there
    teacher.start("x", f"http://127.0.0.1:{port}/form")
    failed = _wait(events, "teach_failed")
    assert f"Nothing answers at http://127.0.0.1:{port}/form" in failed["message"]


def test_start_explains_how_to_get_ollama(monkeypatch):
    from mimic import doctor, start
    from mimic.doctor import Check

    monkeypatch.setattr(doctor, "check_ollama", lambda: (Check("Ollama", False, "no"), []))
    lines = []
    assert start.prepare(log=lines.append) is False
    assert any("https://ollama.com" in line for line in lines)


def test_start_downloads_missing_models_once(monkeypatch):
    from mimic import doctor, start
    from mimic.doctor import Check

    pulled = []
    monkeypatch.setattr(doctor, "check_ollama", lambda: (Check("Ollama", True, "ok"), []))
    models = [Check("Model qwen2.5:7b", True, "ok"), Check("Model qwen2.5vl:7b", False, "no")]
    monkeypatch.setattr(doctor, "check_models", lambda have: models)
    monkeypatch.setattr(doctor, "pull_models", lambda names, host: pulled.extend(names))
    monkeypatch.setattr(doctor, "check_browser", lambda: Check("Browser", True, "ok"))
    monkeypatch.setattr(doctor, "check_storage", lambda: Check("Storage", True, "ok"))
    assert start.prepare(log=lambda *_: None) is True
    assert pulled == ["qwen2.5vl:7b"]
    assert start.prepare(pull=False, log=lambda *_: None) is False


def test_the_demo_form_is_ready_on_first_start(sandbox_server, browser_ok):
    from mimic.start import install_demo_skill

    SkillStore().delete("enter_invoice")
    assert install_demo_skill(sandbox_server) is True
    skill = SkillStore().get("enter_invoice")
    assert {"vendor", "total", "category"} <= set(skill.parameters)
    assert install_demo_skill(sandbox_server) is False  # never twice


def test_start_falls_back_to_the_built_in_database(monkeypatch):
    from mimic import doctor, start
    from mimic.config import get_settings
    from mimic.doctor import Check

    monkeypatch.setattr(doctor, "check_ollama", lambda: (Check("Ollama", True, "ok"), []))
    monkeypatch.setattr(doctor, "check_models", lambda have: [])
    monkeypatch.setattr(doctor, "check_browser", lambda: Check("Browser", True, "ok"))
    monkeypatch.setattr(get_settings(), "database_url", "postgresql://x@localhost:1/db")

    def storage():
        if get_settings().database_url:
            return Check("Storage", False, "postgres: OperationalError: timeout", "start it")
        return Check("Storage", True, "sqlite")

    monkeypatch.setattr(doctor, "check_storage", storage)
    lines = []
    assert start.prepare(log=lines.append) is True
    assert get_settings().database_url == ""
    assert "built-in database" in " ".join(lines)


def test_start_downloads_the_browser_the_first_time(monkeypatch):
    from mimic import doctor, start
    from mimic.doctor import Check

    checks = iter([Check("Browser", False, "missing", "playwright install chromium"),
                   Check("Browser", True, "ok")])  # fmt: skip
    installs = []
    monkeypatch.setattr(doctor, "check_ollama", lambda: (Check("Ollama", True, "ok"), []))
    monkeypatch.setattr(doctor, "check_models", lambda have: [])
    monkeypatch.setattr(doctor, "check_browser", lambda: next(checks))
    monkeypatch.setattr(doctor, "check_storage", lambda: Check("Storage", True, "ok"))
    monkeypatch.setattr(start, "install_browser", lambda: installs.append(1) or True)
    assert start.prepare(log=lambda *_: None) is True
    assert installs == [1]
