"""FastAPI service: create research runs, stream events over SSE, resume on HITL.

    python -m deep_research.serve --port 8000     # ← use this entry point
    # `uvicorn deep_research.api:app` does NOT work on Windows with the
    # Postgres checkpointer: uvicorn hard-codes ProactorEventLoop for win32 and
    # psycopg async rejects it. serve.py passes an explicit selector loop.

The checkpointer owns task state. A single service process runs each active
task and broadcasts a bounded window of recent SSE events to its viewers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, AsyncIterator

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from langgraph.graph import START
from langgraph.types import Command, StateSnapshot
from pydantic import BaseModel

from deep_research.agents.graph import build_graph, initial_input
from deep_research.agents.state import ResearchPlan
from deep_research.core.compat import use_compatible_event_loop
from deep_research.core.config import SourceMode, get_settings
from deep_research.core.llm import is_model_connection_error
from deep_research.core.persistence import open_checkpointer
from deep_research.core.report import (
    normalize_report_links,
    render_clean_report,
    render_evidence_notes,
    report_sources,
)
from deep_research.kb_api import knowledge_documents, router as kb_router

use_compatible_event_loop()

_STATIC_DIR = Path(__file__).resolve().parent / "static"
logger = logging.getLogger(__name__)

_graph: Any = None
_RECENT_RUNS_LIMIT = 32
_MODEL_RETRY_DELAYS = (5.0, 20.0, 60.0)
_resume_lock = asyncio.Lock()


@dataclass
class Run:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    frames: deque[str] = field(default_factory=lambda: deque(maxlen=256))
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    cursor: int = 0
    done: bool = False
    error: str | None = None
    model_retry_at: float | None = None
    task: asyncio.Task[None] | None = None

    def publish(self, frame: str) -> None:
        self.frames.append(frame)
        self.cursor += 1
        self.wake_viewers()

    def wake_viewers(self) -> None:
        self.changed.set()
        self.changed = asyncio.Event()

    async def stream(self, last_event_id: str | None) -> AsyncIterator[str]:
        run_id, _, sequence = (last_event_id or "").partition(":")
        sent = 0
        if run_id == self.id and re.fullmatch(r"[0-9]{1,20}", sequence):
            sent = int(sequence)
        while True:
            # Each viewer has its own cursor. Slow viewers rejoin the retained window.
            offset = self.cursor - len(self.frames)
            batch = list(self.frames)[max(0, sent - offset):]
            if batch:
                sent = max(sent, offset)
                for frame in batch:
                    sent += 1
                    yield f"id: {self.id}:{sent}\n{frame}"
            elif self.done:
                return
            else:
                try:
                    await asyncio.wait_for(self.changed.wait(), timeout=15)
                except TimeoutError:
                    yield ": keep-alive\n\n"


_runs: OrderedDict[str, Run] = OrderedDict()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    global _graph, _resume_lock
    from deep_research.core.tracing import flush_tracing

    async with open_checkpointer() as saver:
        _runs.clear()
        _resume_lock = asyncio.Lock()
        _graph = build_graph(checkpointer=saver)
        try:
            yield
        finally:
            tasks = [run.task for run in _runs.values() if run.task and not run.task.done()]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            _runs.clear()
            flush_tracing()  # ship the last batch before the process exits


app = FastAPI(title="CiteTrace API", lifespan=lifespan)
app.include_router(kb_router)


class ResearchRequest(BaseModel):
    topic: str
    source_mode: SourceMode | None = None


class ResumeRequest(BaseModel):
    approved: bool = True
    edited_plan: ResearchPlan | None = None


def _config(thread_id: str) -> dict[str, Any]:
    from deep_research.core.tracing import apply_tracing

    return apply_tracing(
        {"configurable": {"thread_id": thread_id}}, tags=["web"]
    )


def _pending_interrupt(state: StateSnapshot) -> Any | None:
    """Read a pending HITL interrupt from the checkpoint state.

    astream_events' on_chain_end output does NOT carry __interrupt__ in this
    langgraph version (only ainvoke's return value does), so the graph state
    is the authoritative source. Returns the interrupt value or None.
    """
    for task in state.tasks or []:
        for intr in getattr(task, "interrupts", ()) or ():
            return intr.value
    return None


async def _drive(thread_id: str, run: Run, resume: Command[Any] | None) -> None:
    """Execute from the persisted checkpoint and publish UI events."""
    config = _config(thread_id)
    try:
        for attempt, delay in enumerate((*_MODEL_RETRY_DELAYS, None), 1):
            try:
                events = _graph.astream_events(resume, config=config, version="v2", durability="sync")
                async for event in events:
                    if frame := _to_sse(event):
                        run.publish(frame)
                break
            except Exception as exc:
                if delay is None or not is_model_connection_error(exc):
                    raise
                saved = await _graph.aget_state(config)
                if not saved.next or _pending_interrupt(saved) is not None:
                    raise

                # Approval has already been applied. Replay only the pending checkpoint.
                resume = None
                stage = saved.next[0]
                run.model_retry_at = time.monotonic() + delay
                run.publish(_sse({"event": "model_wait", "retry_in_seconds": int(delay)}))
                logger.info("Research task %s: waiting for model connection (retry %d)", thread_id, attempt)
                await asyncio.sleep(delay)
                run.model_retry_at = None
                run.publish(_sse({"event": "model_resume", "stage": stage}))
        state = await _graph.aget_state(config)
        if frame := _terminal_frame(state):
            run.publish(frame)
    except Exception as exc:
        logger.exception("Research task %s failed", thread_id)
        run.error = f"{type(exc).__name__}: {exc}"
        if is_model_connection_error(exc):
            run.error = f"模型服务仍未连通，任务进度已保存。{run.error}"
        run.publish(_sse({"event": "error", "message": run.error}))
    finally:
        run.model_retry_at = None
        run.done = True
        run.wake_viewers()
        _prune_runs()


def _sse(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _terminal_frame(state: StateSnapshot) -> str | None:
    if (value := _pending_interrupt(state)) is not None:
        return _sse({"event": "interrupt", "interrupt": value})
    if report := state.values.get("report"):
        return _sse({
            "event": "report",
            "report": normalize_report_links(report),
            "sources": report_sources(report, state.values.get("evidences", [])),
        })
    return None


def _to_sse(event: dict[str, Any]) -> str | None:
    """Relay only stage progress and Writer preview to the UI."""
    name = event.get("name", "")
    kind = event.get("event", "")
    if kind == "on_chat_model_stream" and event.get("metadata", {}).get("langgraph_node") == "writer":
        chunk = event.get("data", {}).get("chunk")
        content = getattr(chunk, "content", "")
        if isinstance(content, list):
            content = "".join(
                block if isinstance(block, str) else block.get("text", "") for block in content
            )
        if content:
            return _sse({"event": kind, "name": name, "token": content})
    if kind in {"on_chain_start", "on_chain_end"} and name in {
        "planner", "researcher", "critic", "writer",
    }:
        return _sse({"event": kind, "name": name, "node": name})
    return None


def _prune_runs() -> None:
    finished = [key for key, run in _runs.items() if run.done]
    for key in finished[:-_RECENT_RUNS_LIMIT]:
        del _runs[key]


def _start_run(thread_id: str, resume: Command[Any] | None = None) -> None:
    run = Run()
    _runs[thread_id] = run
    _runs.move_to_end(thread_id)
    run.task = asyncio.create_task(_drive(thread_id, run, resume))


async def _read_state(thread_id: str) -> StateSnapshot:
    if not re.fullmatch(r"[0-9a-f]{32}", thread_id):
        raise HTTPException(status_code=404, detail="unknown thread_id")
    state: StateSnapshot = await _graph.aget_state({"configurable": {"thread_id": thread_id}})
    if not state.values:
        raise HTTPException(status_code=404, detail="unknown thread_id")
    return state


@app.get("/research/{thread_id}")
async def research_status(thread_id: str) -> dict[str, Any]:
    state = await _read_state(thread_id)
    run = _runs.get(thread_id)
    pending = _pending_interrupt(state)
    stage = state.next[0] if state.next else None
    if stage == "draft_plan":
        stage = "planner"
    checkpoint_errors = (
        str(task.error) for task in state.tasks
        if task.error and not isinstance(task.error, asyncio.CancelledError)
    )
    # LangGraph records sibling cancellations alongside the original node failure.
    error = (run.error if run else None) or next(
        (message for message in checkpoint_errors
         if message and message != "CancelledError" and not message.startswith("CancelledError(")),
        None,
    )
    retry_in_seconds = None
    if run and not run.done:
        status = "running"
        if run.model_retry_at is not None:
            status = "waiting_model"
            retry_in_seconds = max(0, round(run.model_retry_at - time.monotonic()))
        error = None
    elif pending is not None:
        status = "awaiting_approval"
    elif state.values.get("report"):
        status = "completed"
    elif error:
        status = "failed"
    elif state.next:
        status = "interrupted"
    else:
        status = "stopped"
    return {
        "thread_id": thread_id,
        "topic": state.values.get("topic"),
        "source_mode": state.values.get("source_mode", get_settings().source_mode),
        "status": status,
        "stage": stage,
        "completed_questions": state.values.get("completed_questions", []),
        "interrupt": pending if status == "awaiting_approval" else None,
        "error": error,
        "retry_in_seconds": retry_in_seconds,
    }


@app.post("/research")
async def create_research(req: ResearchRequest) -> dict[str, str]:
    if not req.topic.strip():
        raise HTTPException(status_code=422, detail="topic must not be empty")
    source_mode = req.source_mode or get_settings().source_mode
    if source_mode == "offline" and not await knowledge_documents(1):
        raise HTTPException(409, "知识库还没有入库文档，请先上传 PDF 或 Markdown。")
    thread_id = uuid.uuid4().hex
    await _graph.aupdate_state(_config(thread_id), initial_input(req.topic, source_mode), as_node=START)
    _start_run(thread_id)
    return {"thread_id": thread_id}


@app.get("/research/{thread_id}/events")
async def stream_events(
    thread_id: str, last_event_id: Annotated[str | None, Header()] = None
) -> StreamingResponse:
    run = _runs.get(thread_id)
    state = await _read_state(thread_id) if run is None else None

    async def gen() -> AsyncIterator[str]:
        if run:
            async for frame in run.stream(last_event_id):
                yield frame
        elif state and (terminal := _terminal_frame(state)):
            yield terminal
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(
        gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
    )


async def _completed_report(thread_id: str) -> tuple[str, dict[str, Any]]:
    state = await _read_state(thread_id)
    report = state.values.get("report")
    if not isinstance(report, str) or not report:
        raise HTTPException(status_code=409, detail="report is not available")
    return normalize_report_links(report), state.values


def _markdown_download(content: str, filename: str) -> Response:
    return Response(
        content,
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/research/{thread_id}/report")
async def read_report(thread_id: str, download: bool = False) -> Response:
    report, state = await _completed_report(thread_id)
    if download:
        return _markdown_download(report, f"report-{thread_id}.md")
    return JSONResponse({
        "topic": state.get("topic", ""),
        "report": report,
        "sources": report_sources(report, state.get("evidences", [])),
    })


@app.get("/research/{thread_id}/report/evidence")
async def download_report_evidence(thread_id: str) -> Response:
    report, state = await _completed_report(thread_id)
    notes = render_evidence_notes(state.get("topic", ""), report, state.get("evidences", []))
    return _markdown_download(notes, f"evidence-{thread_id}.md")


@app.get("/research/{thread_id}/report/clean")
async def download_clean_report(thread_id: str) -> Response:
    report, _ = await _completed_report(thread_id)
    return _markdown_download(render_clean_report(report), f"report-clean-{thread_id}.md")


@app.post("/research/{thread_id}/resume")
async def resume_research(thread_id: str, req: ResumeRequest) -> dict[str, str]:
    async with _resume_lock:
        state = await _read_state(thread_id)
        _ensure_idle(thread_id)
        pending = _pending_interrupt(state)
        if pending is None:
            raise HTTPException(status_code=409, detail="task is not awaiting approval")
        # Older checkpoints have the displayed draft only in the interrupt payload.
        edited = req.edited_plan.model_dump() if req.edited_plan else None
        if edited is None and not state.values.get("plan") and isinstance(pending, dict):
            edited = pending.get("plan")
        _start_run(thread_id, Command(resume={"approved": req.approved, "edited_plan": edited}))
    return {"thread_id": thread_id, "status": "resumed"}


def _ensure_idle(thread_id: str) -> None:
    if (run := _runs.get(thread_id)) and not run.done:
        raise HTTPException(status_code=409, detail="task is already running")


@app.delete("/research/{thread_id}", status_code=204)
async def delete_research(thread_id: str) -> Response:
    async with _resume_lock:
        await _read_state(thread_id)
        _ensure_idle(thread_id)
        await _graph.checkpointer.adelete_thread(thread_id)
        _runs.pop(thread_id, None)
    return Response(status_code=204)


@app.post("/research/{thread_id}/continue")
async def continue_research(thread_id: str) -> dict[str, str]:
    async with _resume_lock:
        state = await _read_state(thread_id)
        _ensure_idle(thread_id)
        if not state.next or _pending_interrupt(state) is not None:
            raise HTTPException(status_code=409, detail="no interrupted stage to continue")
        _start_run(thread_id)
    return {"thread_id": thread_id, "status": "resumed"}


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok", "default_source_mode": get_settings().source_mode}


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """Serve the minimal web UI (single static file, no build step)."""
    return FileResponse(_STATIC_DIR / "index.html")
