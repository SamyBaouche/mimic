"""`mimic start`: everything in one command, for people who never open a terminal again.

It checks that the computer is ready (Ollama, the models, a browser), downloads what is
missing the first time, starts the demo accounting app (so there is something to try at
once) and opens the dashboard. Teaching your own form and dropping invoices happen there.
"""

from __future__ import annotations

import argparse
import socket
import threading
import time
import webbrowser
from pathlib import Path


def _free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def _serve(app, port: int) -> None:
    import uvicorn

    from mimic.config import get_settings

    host = get_settings().mimic_bind
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)


def install_browser() -> bool:
    """Playwright's Chromium, installed into this Python environment."""
    import subprocess
    import sys

    try:
        done = subprocess.run(
            [sys.executable, "-m", "playwright", "install", "chromium"], check=False
        )
        return done.returncode == 0
    except OSError:
        return False


def prepare(pull: bool = True, log=print) -> bool:
    """True when Mimic can read documents and drive a browser on this computer."""
    from mimic.config import get_settings
    from mimic.doctor import check_browser, check_models, check_ollama, check_storage, pull_models

    ollama, available = check_ollama()
    if not ollama.ok:
        log("Mimic needs Ollama, the free app that runs the AI models on your computer.")
        log("  1. Install it from https://ollama.com and open it.")
        log("  2. Run mimic start again.")
        return False
    missing = [c.name.removeprefix("Model ") for c in check_models(available) if not c.ok]
    if missing:
        if not pull:
            log(f"Missing models: {', '.join(missing)}. Run: mimic doctor --pull")
            return False
        log(f"First start: downloading {', '.join(missing)} (once, a few GB)...")
        pull_models(missing, get_settings().ollama_host)
    browser = check_browser()
    if not browser.ok:
        log("Downloading the browser the agent uses (first time only)...")
        install_browser()
        browser = check_browser()
    if not browser.ok:
        log(f"No browser for the agent: {browser.detail}. Run: {browser.fix}")
        return False
    storage = check_storage()
    if not storage.ok and storage.detail.startswith("postgres"):
        # Postgres (DATABASE_URL) is down, usually Docker is closed: keep going on the
        # built-in database rather than showing an empty, broken dashboard.
        log("Postgres is not answering (is Docker running?). Using the built-in database.")
        log(
            "  Forms saved in Postgres come back once it runs: "
            "docker compose --profile postgres up -d db"
        )
        get_settings().database_url = ""
        storage = check_storage()
    if not storage.ok:
        log(f"Mimic can't use its database: {storage.detail}")
        log(f"  {storage.fix}.")
        return False
    return True


def install_demo_skill(url: str, name: str = "enter_invoice") -> bool:
    """Learn the demo app's invoice form once, so a first-time user can drop invoices at once.
    Recorded like a person would do it (one invoice, then Save), in a hidden browser."""
    from mimic.store import SkillStore

    store = SkillStore()
    if store.get(name) is not None:
        return False
    import tempfile

    from playwright.sync_api import sync_playwright

    from mimic.recorder import Recorder, launch_browser
    from mimic.skills import draft_skill

    recorder = Recorder(name, url, Path(tempfile.mkdtemp()))
    with sync_playwright() as p:
        browser = launch_browser(p, headless=True)
        context = browser.new_context(viewport=recorder.recording.viewport)
        recorder.attach(context)
        page = context.new_page()
        page.goto(url)
        page.fill("#vendor", "Bureau Plus")
        page.fill("#invoice_number", "F-1001")
        page.fill("#date", "2026-11-01")
        page.fill("#total", "418.90")
        page.select_option("#category", "Office supplies")
        page.click("#save-btn")
        page.wait_for_url("**saved=1")
        page.wait_for_timeout(250)
        recorder.capture_outcome(page)
        browser.close()
    store.save(draft_skill(recorder.recording), None)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mimic start", description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=8765, help="Dashboard port")
    parser.add_argument("--no-demo", action="store_true", help="Do not start the demo app")
    parser.add_argument("--no-open", action="store_true", help="Do not open the browser")
    parser.add_argument("--no-pull", action="store_true", help="Never download models")
    args = parser.parse_args(argv)

    from mimic.config import get_settings
    from mimic.server import create_app

    print("Getting Mimic ready...")
    if not prepare(pull=not args.no_pull):
        return 1
    settings = get_settings()
    if not args.no_demo:
        from mimic.cli import prepare_sandbox_data
        from mimic.sandbox import app as sandbox_app

        data = Path("sandbox/data")
        prepare_sandbox_data(data)
        sandbox_app.set_mail_dir(data / "mail")
        port = 8001
        if _free(port):
            _serve(sandbox_app.app, port)
        settings.sandbox_url = f"http://localhost:{port}"
        print(f"Demo accounting app: {settings.sandbox_url}  (sample invoices in {data})")
        try:
            if install_demo_skill(settings.sandbox_url):
                print("Demo form learned: enter_invoice (drop the sample invoices to try it)")
        except Exception as exc:  # noqa: BLE001 - teaching it by hand still works
            print(f"  ! Could not prepare the demo form ({type(exc).__name__}).")
    if not _free(args.port):
        print(f"Port {args.port} is busy: is Mimic already running? Try --port 8766.")
        return 1
    url = f"http://localhost:{args.port}"
    _serve(create_app(), args.port)
    print(f"\nMimic is ready: {url}")
    print("  1. Teach a new form (your accounting software), or use the demo one.")
    print("  2. Drop your invoices.  3. Press Start, and approve each filled form.")
    print("Keep this window open while you use Mimic (Ctrl+C to quit).")
    if not args.no_open:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("\nBye.")
    return 0
