"""Mimic dashboard: watch the agent work live and approve its plans from the browser.

    uv run python -m mimic.server          # opens http://localhost:8765

FastAPI serves one page and a WebSocket. The agent runs in a worker thread with the same
run_batch() as the CLI; it publishes events (and screencast frames) on an EventBus, and a
WebApprover turns the page's buttons into the same decisions the console prompt makes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
import traceback
import uuid
import webbrowser
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel

from mimic.approval import WebApprover
from mimic.config import get_settings
from mimic.events import EventBus
from mimic.ledger import Ledger

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 25 * 1024 * 1024  # bytes per document


class RunRequest(BaseModel):
    workflow: str | None = None  # path to a workflow .yml: runs it instead of one skill
    skill: str = "enter_invoice"
    source: str = "data"  # data | docs
    path: str | None = None
    layout: str = "v1"
    limit: int = 10
    review: bool = True
    confirm_submit: bool = False
    heal: bool = True
    cursor: bool = True  # draw a moving mouse pointer in the agent browser


class TeachRequest(BaseModel):
    name: str
    url: str


class RunManager:
    """One run at a time, executed in a worker thread."""

    def __init__(self, bus: EventBus, runner=None):
        self.bus = bus
        self.approver: WebApprover | None = None
        self.thread: threading.Thread | None = None
        self.runner = runner or default_runner

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, req: RunRequest) -> None:
        if self.running:
            raise RuntimeError("A run is already in progress")
        self.bus.clear()
        self.approver = WebApprover(self.bus.publish, confirm_submit=req.confirm_submit)
        emit = LiveEmitter(self.bus.publish)

        def target():
            try:
                self.runner(req, self.approver if req.review else None, emit)
            except Exception as exc:  # noqa: BLE001 - surfaced in the page
                traceback.print_exc()
                self.bus.publish({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

        self.thread = threading.Thread(target=target, daemon=True, name="mimic-run")
        self.thread.start()

    def decide(self, message: dict) -> None:
        if self.approver is not None:
            self.approver.decide(message)


class LiveEmitter:
    """The publish function handed to run_batch; asks for screencast frames."""

    wants_frames = True

    def __init__(self, publish):
        self.publish = publish

    def __call__(self, event: dict) -> None:
        self.publish(event)


def workflow_runner(req: RunRequest, approver, emit) -> None:
    """The same run_workflow() as `mimic workflow run`, reviewed from the page."""
    get_settings().mimic_cursor = req.cursor
    from mimic.approval import WebWorkflowReview
    from mimic.extract import DocumentExtractor
    from mimic.healing import Healer, HealMemory
    from mimic.llm import OllamaClient
    from mimic.run import _load_matcher
    from mimic.vision import VisionLocator
    from mimic.workflow import ReadStep, _skills, lint_workflow, load_workflow, run_workflow

    settings = get_settings()
    wf = load_workflow(Path(req.workflow))
    try:
        skills = _skills(wf)
    except SystemExit as exc:  # unknown skill: say it in the page
        raise ValueError(str(exc)) from None
    problems = lint_workflow(wf, skills)
    if problems:
        raise ValueError("Fix the workflow first:\n- " + "\n- ".join(problems))
    client = OllamaClient()
    extractor = None
    if any(isinstance(s, ReadStep) for s in wf.steps):
        extractor = DocumentExtractor(client, settings.vision_model)
    healer = None
    if req.heal:
        healer = Healer(
            embedder=client.embed,
            vision=VisionLocator(client, settings.vision_model),
            memory=HealMemory(use_db=True),
            matcher=_load_matcher(),
        )
    review = WebWorkflowReview(approver) if approver is not None else None
    emit({"type": "status", "message": f"Reading the items of {wf.name}..."})
    try:
        run_workflow(
            wf, skills, extractor, review, healer, client, settings.planner_model,
            limit=req.limit, log=lambda m: emit({"type": "status", "message": str(m).strip()}),
            emit=emit,
        )  # fmt: skip
    except SystemExit as exc:  # app not running...: say it in the page
        raise ValueError(str(exc)) from None


def default_runner(req: RunRequest, approver, emit) -> None:
    """Build everything the CLI builds, then call the same run_batch()."""
    if req.workflow:
        return workflow_runner(req, approver, emit)
    get_settings().mimic_cursor = req.cursor
    from mimic.healing import Healer, HealMemory
    from mimic.llm import OllamaClient
    from mimic.run import _load_matcher, collect_options, records_from_documents, run_batch
    from mimic.store import SkillStore
    from mimic.vision import VisionLocator

    settings = get_settings()
    skill = SkillStore().get(req.skill)
    if skill is None:
        raise ValueError(f"Unknown skill '{req.skill}'")
    url = skill.start_url or settings.sandbox_url
    client = OllamaClient()

    titles = flags = truth = None
    if req.source == "docs":
        from mimic.extract import DocumentExtractor

        folder = Path(req.path or "sandbox/data/documents")
        emit({"type": "status", "message": f"Reading documents in {folder}..."})
        extractor = DocumentExtractor(client, settings.vision_model)
        records, titles, flags, truth = records_from_documents(
            skill, folder, extractor, collect_options(skill, url, req.layout), req.limit, emit
        )
    else:
        from mimic.tables import load_records, strip_results

        path = Path(req.path or "sandbox/data/invoices.json")
        records = strip_results(load_records(path))[: req.limit]

    healer = None
    if req.heal:
        healer = Healer(
            embedder=client.embed,
            vision=VisionLocator(client, settings.vision_model),
            memory=HealMemory(use_db=True),
            matcher=_load_matcher(),
        )
    run_batch(
        skill,
        records,
        url,
        req.layout,
        client=client,
        healer=healer,
        approver=approver,
        truth=truth,
        titles=titles,
        flags=flags,
        emit=emit,
        ledger=Ledger() if req.source == "docs" and not truth else None,
        journal=True,
    )


def create_app(manager: RunManager | None = None) -> FastAPI:
    bus = manager.bus if manager else EventBus()
    manager = manager or RunManager(bus)
    app = FastAPI(title="Mimic dashboard")
    app.state.manager = manager
    from mimic.teach import Teacher

    teacher = Teacher(bus.publish)
    app.state.teacher = teacher

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/exports/{run_id}.xlsx")
    def export_excel(run_id: str):
        from mimic.journal import excel_path

        path = excel_path(run_id)
        if path is None:
            raise HTTPException(404, "No Excel file for this run")
        name = f"invoices-{time.strftime('%Y-%m-%d')}.xlsx"
        return FileResponse(path, filename=name)

    @app.get("/api/exports/{run_id}.eml")
    def export_email(run_id: str):
        from fastapi import Response

        from mimic.journal import approval_email

        data = approval_email(run_id)
        if data is None:
            raise HTTPException(404, "No Excel file for this run")
        name = f"invoices-for-approval-{time.strftime('%Y-%m-%d')}.eml"
        disposition = {"Content-Disposition": f'attachment; filename="{name}"'}
        return Response(data, media_type="message/rfc822", headers=disposition)

    @app.get("/api/sessions/{name}")
    def session_status(name: str):
        from mimic import sessions

        return {"signed_in": sessions.load(name) is not None}

    @app.delete("/api/sessions/{name}")
    def session_forget(name: str):
        from mimic import sessions

        return {"forgotten": sessions.forget(name)}

    @app.get("/api/skills")
    def skills():
        try:
            from mimic.store import SkillStore

            store = SkillStore()
            out = []
            for name in store.list_names():
                skill = store.get(name)
                out.append(
                    {"name": name, "description": skill.description, "parameters": skill.parameters}
                )
            return out
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, f"Skill library unavailable: {type(exc).__name__}") from exc

    @app.get("/api/workflows")
    def workflows():
        """Workflow files next to where `mimic serve` runs (., workflows/, examples/)."""
        from mimic.workflow import RunStep, load_workflow

        out = []
        for folder in (Path("."), Path("workflows"), Path("examples")):
            for path in sorted(folder.glob("*.y*ml")):
                try:
                    wf = load_workflow(path)
                except Exception:  # noqa: BLE001 - not a workflow file
                    continue
                skills = [s.run for s in wf.steps if isinstance(s, RunStep)]
                out.append(
                    {
                        "path": str(path),
                        "name": wf.name,
                        "description": wf.description,
                        "skills": skills,
                    }
                )
        return out

    @app.post("/api/teach", status_code=202)
    def teach(req: TeachRequest):
        """Open a browser on the form; the person fills one invoice, then presses Finish."""
        if manager.running:
            raise HTTPException(409, "A run is in progress. Stop it first.")
        try:
            return teacher.start(req.name, req.url)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/teach/finish")
    def teach_finish():
        teacher.finish()
        return {"finishing": True}

    @app.post("/api/teach/cancel")
    def teach_cancel():
        teacher.cancel()
        return {"cancelled": True}

    @app.post("/api/upload")
    async def upload(files: list[UploadFile]):
        """Invoices dropped on the page: saved under ~/.mimic/inbox/<time>/, ready to run."""
        from mimic.extract import DOC_TYPES

        stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        folder = Path(get_settings().mimic_home) / "inbox" / stamp
        folder.mkdir(parents=True, exist_ok=True)
        saved, skipped = [], []
        for f in files:
            name = Path(f.filename or "document").name  # never a path from the browser
            data = await f.read()
            if Path(name).suffix.lower() not in DOC_TYPES or len(data) > MAX_UPLOAD:
                skipped.append(name)
                continue
            (folder / name).write_bytes(data)
            saved.append(name)
        if not saved:
            folder.rmdir()
            raise HTTPException(400, "No readable document (PDF, photo, Excel, CSV, text, HTML).")
        return {"path": str(folder), "saved": saved, "skipped": skipped}

    @app.get("/api/state")
    def state():
        return {"running": manager.running}

    @app.post("/api/runs", status_code=202)
    def start(req: RunRequest):
        if teacher.busy:
            raise HTTPException(409, "Finish teaching the form first.")
        try:
            manager.start(req)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"started": True}

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        await socket.accept()
        queue = bus.subscribe()

        async def send():
            while True:
                await socket.send_text(json.dumps(await queue.get()))

        async def receive():
            while True:
                manager.decide(json.loads(await socket.receive_text()))

        sender = asyncio.create_task(send())
        try:
            await receive()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            sender.cancel()
            bus.unsubscribe(queue)

    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Mimic live dashboard")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true", help="Do not open the browser")
    args = parser.parse_args(argv)

    import uvicorn

    url = f"http://localhost:{args.port}"
    print(f"Mimic dashboard on {url}  (Ctrl+C to stop)")
    if not args.no_open:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
