"""Teach Mimic a form from the dashboard: no terminal, no files to move.

The person clicks "Teach a new form", gives it a name and the address of the page (their
accounting software, a supplier portal...). A browser window opens on their computer; they
fill one invoice as usual and press the save button; then "Finish" in the dashboard. Mimic
records the demonstration, learns the skill (the same steps as `mimic record` + `mimic learn`)
and it is ready to use on dropped invoices.
"""

from __future__ import annotations

import re
import threading
import traceback
from pathlib import Path

SLUG = re.compile(r"[^a-z0-9_]+")


def skill_name(text: str) -> str:
    """'Enter invoice (QuickBooks)' -> 'enter_invoice_quickbooks'."""
    name = SLUG.sub("_", text.strip().lower()).strip("_")
    return name[:60] or "my_form"


def check_url(url: str) -> str:
    url = url.strip()
    if not url:
        raise ValueError("Give the address of the page with the form.")
    if not re.match(r"^https?://", url):
        url = "https://" + url if "." in url.split("/")[0] else "http://" + url
    return url


class Teacher:
    """One recording at a time, in a worker thread (Playwright's sync API stays in it)."""

    def __init__(self, publish, demo=None, headless: bool = False):
        self.publish = publish
        self.demo = demo  # tests: fills the form instead of a person, then finishes
        self.headless = headless
        self.thread: threading.Thread | None = None
        self._finish = threading.Event()
        self._cancel = threading.Event()

    @property
    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, name: str, url: str) -> dict:
        if self.busy:
            raise RuntimeError("Already recording a form. Finish it first.")
        name, url = skill_name(name), check_url(url)
        self._finish.clear()
        self._cancel.clear()
        self.thread = threading.Thread(
            target=self._run, args=(name, url, self.headless), daemon=True, name="mimic-teach"
        )
        self.thread.start()
        return {"name": name, "url": url}

    def finish(self) -> None:
        self._finish.set()

    def cancel(self) -> None:
        self._cancel.set()
        self._finish.set()

    # ---------------------------------------------------------------- worker

    def _run(self, name: str, url: str, headless: bool) -> None:
        try:
            recording = self._record(name, url, headless)
            if self._cancel.is_set():
                self.publish({"type": "teach_cancelled", "name": name})
                return
            if not recording.events:
                self.publish({"type": "teach_failed", "name": name,
                              "message": "Nothing was recorded. Fill the form in the window "
                                         "that opens, then press Finish."})  # fmt: skip
                return
            self.publish({"type": "teach_learning", "name": name, "steps": len(recording.events)})
            skill = self._learn(recording)
            self.publish(
                {
                    "type": "teach_done",
                    "name": skill.name,
                    "parameters": skill.parameters,
                    "steps": len(skill.steps),
                    "description": skill.description,
                }
            )
        except Exception as exc:  # noqa: BLE001 - shown in the page
            traceback.print_exc()
            self.publish({"type": "teach_failed", "name": name, "message": _explain(exc, url)})

    def _record(self, name: str, url: str, headless: bool):
        from playwright.sync_api import sync_playwright

        from mimic import sessions
        from mimic.config import get_settings
        from mimic.recorder import Recorder, launch_browser

        out = Path(get_settings().mimic_home) / "recordings" / name
        recorder = Recorder(name, url, out)
        with sync_playwright() as p:
            browser = launch_browser(p, headless=headless)
            context = browser.new_context(viewport=recorder.recording.viewport)
            recorder.attach(context)
            page = context.new_page()
            page.goto(url)
            self.publish({"type": "teach_started", "name": name, "url": url})
            if self.demo is not None:
                self.demo(page)
                self._finish.set()
            seen = 0
            while not self._finish.is_set():
                open_pages = [pg for pg in context.pages if not pg.is_closed()]
                if not open_pages:
                    break  # the person closed the window: same as Finish
                open_pages[-1].wait_for_timeout(250)  # lets Playwright deliver the events
                seen = self._report_steps(recorder.recording.events, seen)
            open_pages = [pg for pg in context.pages if not pg.is_closed()]
            if open_pages:
                open_pages[-1].wait_for_timeout(300)  # flush the last events
                recorder.capture_outcome(open_pages[-1])
            self._report_steps(recorder.recording.events, seen)
            sessions.save(context, name)  # signed in while teaching: stay signed in
            browser.close()
        recorder.save()
        return recorder.recording

    def _report_steps(self, events, seen: int) -> int:
        """Show each new step in the page as it is recorded."""
        for event in events[seen:]:
            target = event.element.label or event.element.text or event.element.selector
            shown = "********" if event.secret else (event.value or "")
            self.publish({"type": "teach_step", "count": event.index + 1, "kind": event.kind,
                          "target": target, "value": shown})  # fmt: skip
        return len(events)

    def _learn(self, recording):
        from mimic.config import get_settings
        from mimic.llm import OllamaClient
        from mimic.skills import draft_skill, refine_skill
        from mimic.store import SkillStore

        settings = get_settings()
        client = OllamaClient()
        skill = draft_skill(recording)
        try:
            skill = refine_skill(skill, client, settings.planner_model)
        except Exception:  # noqa: BLE001 - the heuristic draft already works
            pass
        try:
            embedding = client.embed([skill.embedding_text()])[0]
        except Exception:  # noqa: BLE001 - only skill search needs it
            embedding = None
        SkillStore().save(skill, embedding)
        return skill


def _explain(exc: Exception, url: str) -> str:
    text = str(exc)
    if "ERR_CONNECTION_REFUSED" in text or "ERR_NAME_NOT_RESOLVED" in text:
        return f"Nothing answers at {url}. Check the address, or start the app first."
    return f"{type(exc).__name__}: {text[:200]}"
