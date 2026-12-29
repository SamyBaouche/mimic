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


class ImapRequest(BaseModel):
    host: str = "imap.gmail.com"
    user: str
    password: str
    folder: str = "INBOX"
    days: int = 14


class ModelChoice(BaseModel):
    vision: str
    text: str


class RenameRequest(BaseModel):
    name: str


def _imap_hint(exc: Exception) -> str:
    text = str(exc)
    if "AUTHENTICATIONFAILED" in text.upper() or "Invalid credentials" in text:
        return ("wrong email or password. Gmail needs an app password "
                "(Google account > Security > App passwords), not your usual password")  # fmt: skip
    if isinstance(exc, OSError):
        return f"cannot reach the server ({text})"
    return text


class TeachRequest(BaseModel):
    name: str
    url: str


def plain_error(exc: Exception) -> str:
    """What went wrong, in words a person can act on (the traceback stays in the terminal)."""
    import httpx

    host = get_settings().ollama_host.rstrip("/")
    if isinstance(exc, httpx.ConnectError):
        try:
            url = str(exc.request.url)
        except RuntimeError:  # no request attached
            url = ""
        if not url or url.startswith(host):
            return f"Ollama is not running ({host}). Open the Ollama app, then press Start again."
        return f"Could not reach {url}. Is it running?"
    text = str(exc)
    if isinstance(exc, httpx.HTTPStatusError) and "not found" in text.lower():
        return f"{text}. Install it with ollama pull, or pick another model in Settings > Models."
    return f"{type(exc).__name__}: {exc}"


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
                self.bus.publish({"type": "error", "message": plain_error(exc)})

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

    titles = flags = truth = memory = folder = learner = None
    if req.source == "docs":
        from mimic.extract import DocumentExtractor

        folder = Path(req.path or "sandbox/data/documents")
        emit({"type": "status", "message": f"Reading documents in {folder}..."})
        memory = None
        if not (folder / "truth.json").exists():  # a benchmark set reads without memory
            from mimic.run import _memory

            memory = _memory(client)
        extractor = DocumentExtractor(client, settings.vision_model, memory=memory)
        records, titles, flags, truth = records_from_documents(
            skill, folder, extractor, collect_options(skill, url, req.layout), req.limit, emit
        )
        if not truth:  # real invoices: what the person keeps or corrects teaches the checker
            from mimic.learning import Learner

            learner = Learner(extractor)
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
        memory=memory,
        documents_dir=folder if req.source == "docs" else None,
        learner=learner,
    )
    if learner is not None:
        learner.maybe_retrain(emit)  # in the background, once enough corrections came in


LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
UNSAFE = {"POST", "PUT", "PATCH", "DELETE"}


def _hostname(value: str) -> str:
    """'localhost:8765' -> 'localhost', '[::1]:8765' -> '::1', 'http://x:1' -> 'x'."""
    value = value.strip().lower().split("://", 1)[-1].split("/", 1)[0]
    if value.startswith("["):
        return value[1:].split("]", 1)[0]
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def allowed_hosts() -> set[str]:
    extra = {h.strip().lower() for h in get_settings().mimic_allowed_hosts.split(",") if h.strip()}
    return LOCAL_HOSTS | extra


class LocalOnly:
    """The dashboard has no sign-in, so a web page must never be able to drive it. A page on
    another site can still reach localhost through DNS rebinding (its own domain made to point
    at 127.0.0.1): refuse any request whose Host is not this computer, and any state-changing
    request or WebSocket whose Origin is another site."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
        hosts = allowed_hosts()
        bad = _hostname(headers.get("host", "")) not in hosts
        origin = headers.get("origin")
        if (
            origin
            and origin != "null"
            and (scope["type"] == "websocket" or scope.get("method") in UNSAFE)
        ):
            bad = bad or _hostname(origin) not in hosts
        elif origin == "null" and scope.get("method") in UNSAFE:
            bad = True
        if not bad:
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await receive()  # the connect message
            return await send({"type": "websocket.close", "code": 4403})
        body = b"Mimic only answers on this computer (http://localhost). See MIMIC_ALLOWED_HOSTS."
        await send({"type": "http.response.start", "status": 403,
                    "headers": [(b"content-type", b"text/plain; charset=utf-8")]})  # fmt: skip
        await send({"type": "http.response.body", "body": body})


def create_app(manager: RunManager | None = None) -> FastAPI:
    bus = manager.bus if manager else EventBus()
    manager = manager or RunManager(bus)
    app = FastAPI(title="Mimic dashboard")
    app.add_middleware(LocalOnly)
    app.state.manager = manager
    from mimic.ollama_models import apply_saved

    apply_saved()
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
        from mimic.mailbox import MAIL_TYPES, invoices_from_mail

        stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        folder = Path(get_settings().mimic_home) / "inbox" / stamp
        folder.mkdir(parents=True, exist_ok=True)
        saved, skipped = [], []
        for f in files:
            name = Path(f.filename or "document").name  # never a path from the browser
            data = await f.read()
            suffix = Path(name).suffix.lower()
            if suffix not in DOC_TYPES | MAIL_TYPES or len(data) > MAX_UPLOAD:
                skipped.append(name)
                continue
            if suffix in MAIL_TYPES:  # an email dragged from Outlook: keep its invoice
                mail = folder / ".mail" / name
                mail.parent.mkdir(exist_ok=True)
                mail.write_bytes(data)
                try:
                    got = invoices_from_mail(mail, folder)
                except Exception:  # noqa: BLE001 - a broken email is skipped, not fatal
                    got = []
                saved += got
                if not got:
                    skipped.append(name)
                continue
            (folder / name).write_bytes(data)
            saved.append(name)
        if not saved:
            import shutil

            shutil.rmtree(folder, ignore_errors=True)
            raise HTTPException(400, "No readable document (PDF, photo, Excel, CSV, text, email).")
        return {"path": str(folder), "saved": saved, "skipped": skipped}

    @app.get("/api/health")
    def model_health():
        from mimic.health import report

        return report()

    @app.get("/api/learning")
    def learning_status():
        from mimic.learning import status

        return status()

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics():
        """Prometheus scrape endpoint (see mimic.metrics and docker/grafana)."""
        from fastapi.responses import PlainTextResponse

        from mimic import metrics

        return PlainTextResponse(metrics.render(), media_type="text/plain; version=0.0.4")

    @app.get("/api/models")
    def models_list():
        from mimic.ollama_models import SUGGESTED, installed

        s = get_settings()
        have = installed()
        return {"vision": s.vision_model, "text": s.planner_model, "installed": have,
                "ollama": bool(have), "suggested": SUGGESTED}  # fmt: skip

    @app.post("/api/models")
    def models_choose(req: ModelChoice):
        from mimic.ollama_models import installed, save_choice

        if manager.running:
            raise HTTPException(409, "A run is in progress")
        have = {m["name"]: m for m in installed()}
        for role, name in (("vision", req.vision), ("text", req.text)):
            if name not in have:
                raise HTTPException(400, f"{name} is not installed. Install it: ollama pull {name}")
            if role == "vision" and not have[name]["vision"]:
                raise HTTPException(400, f"{name} cannot read images: choose a vision model")
        save_choice(req.vision, req.text)
        return {"vision": req.vision, "text": req.text}

    @app.post("/api/inbox/imap")
    def inbox_imap(req: ImapRequest):
        """Invoices from an email inbox (Gmail with an app password, or any IMAP server).
        Read-only, and the password is used for this request only, never saved."""
        from mimic.mailbox import fetch_imap

        stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        folder = Path(get_settings().mimic_home) / "inbox" / stamp
        try:
            saved, looked = fetch_imap(
                req.host, req.user, req.password, folder, req.folder, req.days
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(400, f"Could not read the inbox: {_imap_hint(exc)}") from None
        if not saved:
            raise HTTPException(
                404, f"No invoice found in the last {req.days} days ({looked} emails)."
            )
        return {"path": str(folder), "saved": saved, "skipped": [], "emails": looked}

    @app.delete("/api/skills/{name}")
    def skill_delete(name: str):
        from mimic import sessions
        from mimic.store import SkillStore

        if manager.running:
            raise HTTPException(409, "A run is in progress")
        if not SkillStore().delete(name):
            raise HTTPException(404, f"No form named {name}")
        sessions.forget(name)
        return {"deleted": name}

    @app.post("/api/skills/{name}/rename")
    def skill_rename(name: str, req: RenameRequest):
        import shutil

        from mimic import sessions
        from mimic.store import SkillStore
        from mimic.teach import skill_name

        store = SkillStore()
        skill, new = store.get(name), skill_name(req.name)
        if skill is None:
            raise HTTPException(404, f"No form named {name}")
        if not new or store.get(new) is not None:
            raise HTTPException(409, f"A form named {new or req.name} already exists")
        embedding = store.embedding(name)
        skill.name = new
        store.save(skill, embedding)
        store.delete(name)
        old = sessions.session_path(name)
        if old.exists():
            shutil.move(str(old), str(sessions.session_path(new)))
        return {"renamed": new}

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
