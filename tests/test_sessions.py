"""Stay signed in: the session saved while teaching opens the next run already signed in."""

import pytest

from mimic import sessions


@pytest.fixture(scope="module")
def browser_ok():
    from playwright.sync_api import sync_playwright

    from mimic.recorder import launch_browser

    try:
        with sync_playwright() as p:
            launch_browser(p, headless=True).close()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"No Chromium available: {exc}")


def test_a_saved_sign_in_comes_back_in_a_new_browser(sandbox_server, browser_ok):
    from playwright.sync_api import sync_playwright

    from mimic.recorder import launch_browser

    sessions.forget("enter_invoice")
    with sync_playwright() as p:
        browser = launch_browser(p, headless=True)
        ctx = browser.new_context()
        page = ctx.new_page()
        page.goto(sandbox_server)
        ctx.add_cookies([{"name": "session", "value": "signed-in", "url": sandbox_server}])
        assert sessions.save(ctx, "enter_invoice")
        browser.close()

        browser = launch_browser(p, headless=True)  # a later run, a fresh browser
        ctx = browser.new_context(storage_state=sessions.load("enter_invoice"))
        cookies = {c["name"]: c["value"] for c in ctx.cookies()}
        browser.close()
    assert cookies.get("session") == "signed-in"


def test_sessions_are_private_and_can_be_forgotten(tmp_path, monkeypatch):
    import os
    import stat

    class Ctx:
        def storage_state(self, path):
            open(path, "w").write("{}")

    assert sessions.save(Ctx(), "my form/../x")
    path = sessions.session_path("my form/../x")
    assert path.parent.name == "sessions" and ".." not in path.name
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert sessions.forget("my form/../x") and sessions.load("my form/../x") is None


def test_no_session_means_a_normal_browser():
    sessions.forget("never_taught")
    assert sessions.load("never_taught") is None
