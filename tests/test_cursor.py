"""The visible cursor: it moves and types, but never changes what the agent does."""

import httpx
import pytest
from playwright.sync_api import sync_playwright
from test_workflow import _record

from mimic.agent import ReplayAgent
from mimic.cursor import Cursor
from mimic.recorder import launch_browser

RECORD = {"vendor": "AquaNet Supply", "invoice_number": "INV-1", "date": "2026-08-27",
          "total": "2270.12", "category": "Utilities"}  # fmt: skip


def _demo(page):
    page.fill("#vendor", "V")
    page.fill("#invoice_number", "N")
    page.fill("#date", "2026-11-01")
    page.fill("#total", "10.00")
    page.select_option("#category", "Software")
    page.click("#save-btn")
    page.wait_for_url("**saved=1")


def test_text_fields_type_visibly_but_dates_and_numbers_do_not():
    assert Cursor.types_visibly("text", "AquaNet")
    assert Cursor.types_visibly(None, "a note")  # textarea
    assert not Cursor.types_visibly("date", "2026-08-27")
    assert not Cursor.types_visibly("number", "2270.12")
    assert not Cursor.types_visibly("password", "secret")
    assert not Cursor.types_visibly("text", "")


def test_a_run_with_the_cursor_enters_the_same_values(sandbox_server, tmp_path):
    skill = _record(sandbox_server, tmp_path / "rec", "enter_invoice", _demo)
    httpx.delete(sandbox_server + "api/entries")
    with sync_playwright() as p:
        try:
            browser = launch_browser(p, headless=True)
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"No Chromium available: {exc}")
        page = browser.new_page()
        page.goto(sandbox_server)
        agent = ReplayAgent(page, cursor=True, skill_name="enter_invoice")
        result = agent.run(skill.render(RECORD))
        drawn = page.evaluate("() => !!document.getElementById('__mimic_cursor')")
        moved = page.evaluate("() => window.__mimicCursor.pos()")
        browser.close()
    assert result.success, [s.error for s in result.steps]
    assert drawn and moved["y"] > 0  # the overlay exists after the navigation too
    entry = httpx.get(sandbox_server + "api/entries").json()[-1]
    assert entry["vendor"] == "AquaNet Supply" and entry["total"] == 2270.12
    assert entry["category"] == "Utilities"


def test_the_cursor_is_off_unless_asked(sandbox_server):
    with sync_playwright() as p:
        try:
            browser = launch_browser(p, headless=True)
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"No Chromium available: {exc}")
        page = browser.new_page()
        page.goto(sandbox_server)
        assert ReplayAgent(page).cursor is None
        browser.close()
