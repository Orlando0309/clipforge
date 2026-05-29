"""FastAPI app.

Endpoints:
  GET  /                    -> HTML UI
  POST /jobs                -> create a job from upload or YouTube URL
  GET  /jobs/{id}/stream    -> SSE stream of progress + final clips
  GET  /jobs/{id}           -> current state as JSON
  GET  /clips/{filename}    -> serve a rendered mp4
"""
from __future__ import annotations

import asyncio
import json
import shutil
import traceback
import uuid
from pathlib import Path
from typing import Optional, List

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sse_starlette.sse import EventSourceResponse

from .config import settings
from .graph import GRAPH
from .state import GraphState
from . import settings_store

app = FastAPI(title="ClipForge")

BASE = Path(__file__).parent
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
templates = Jinja2Templates(directory=BASE / "templates")

# In-memory job registry. For production, swap for Redis/SQLite.
JOBS: dict[str, GraphState] = {}
JOB_EVENTS: dict[str, asyncio.Queue] = {}


# ─── routes ───────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "default_sensitivity": settings.sensitivity,
            "default_max_clips": settings.max_clips,
            "default_min_duration": settings.clip_min_duration,
            "default_max_duration": settings.clip_max_duration,
            "default_target_duration": settings.clip_target_duration,
            "llm_model": settings.llm_model,
        },
    )


_VALID_CLIP_TYPES = {"reaction", "funny", "fail/win", "wholesome", "drama", "quotable", "unexpected"}


@app.post("/jobs")
async def create_job(
    youtube_url: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
    sensitivity: float = Form(settings.sensitivity),
    max_clips: int = Form(settings.max_clips),
    clip_min_duration: int = Form(settings.clip_min_duration),
    clip_max_duration: int = Form(settings.clip_max_duration),
    clip_target_duration: int = Form(settings.clip_target_duration),
    clip_types: Optional[List[str]] = Form(None),
    extra_prompt: str = Form(""),
):
    if not youtube_url and not file:
        raise HTTPException(400, "Provide either youtube_url or file.")
    if youtube_url and file and file.filename:
        raise HTTPException(400, "Provide only one of youtube_url or file.")

    # Per-video parameters: clamp to sane bounds and keep min <= target <= max.
    # Auto-cut: `sensitivity` (0..1) drives the threshold; `max_clips` 0 = no cap.
    sensitivity = max(0.0, min(1.0, sensitivity))
    max_clips = max(0, min(30, max_clips))
    clip_min_duration = max(5, min(180, clip_min_duration))
    clip_max_duration = max(clip_min_duration, min(180, clip_max_duration))
    clip_target_duration = max(clip_min_duration, min(clip_max_duration, clip_target_duration))

    # Editorial bias from the UI. Validate against the known vibe set; the
    # "auto" pseudo-type and anything unrecognised get dropped silently.
    types_in = [t.strip().lower() for t in (clip_types or []) if t and t.strip()]
    types_clean = [t for t in types_in if t in _VALID_CLIP_TYPES]
    extra_prompt = (extra_prompt or "").strip()[:500]

    job_id = uuid.uuid4().hex[:12]

    state: GraphState = {
        "job_id": job_id,
        "status": "queued",
        "progress": 0.0,
        "log": [],
        "sensitivity": sensitivity,
        "max_clips": max_clips,
        "clip_min_duration": clip_min_duration,
        "clip_max_duration": clip_max_duration,
        "clip_target_duration": clip_target_duration,
        "clip_types": types_clean,
        "extra_prompt": extra_prompt,
    }
    if youtube_url:
        state["source_type"] = "youtube"
        state["source_url"] = youtube_url.strip()
    else:
        # Save the upload to disk
        suffix = Path(file.filename).suffix or ".mp4"
        upload_path = settings.upload_dir / f"{job_id}_src{suffix}"
        with upload_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        state["source_type"] = "upload"
        state["source_path"] = str(upload_path)

    JOBS[job_id] = state
    JOB_EVENTS[job_id] = asyncio.Queue()

    # Kick off the pipeline in the background
    asyncio.create_task(_run_job(job_id))

    return {"job_id": job_id}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "Unknown job_id")
    state = JOBS[job_id]
    return JSONResponse(_serialisable(state))


@app.get("/jobs/{job_id}/stream")
async def stream_job(job_id: str, request: Request):
    if job_id not in JOBS:
        raise HTTPException(404, "Unknown job_id")
    queue = JOB_EVENTS[job_id]

    async def event_gen():
        # Send current snapshot first
        yield {"event": "snapshot", "data": json.dumps(_serialisable(JOBS[job_id]))}
        while True:
            if await request.is_disconnected():
                break
            try:
                msg = await asyncio.wait_for(queue.get(), timeout=15)
            except asyncio.TimeoutError:
                # Heartbeat to keep proxies happy
                yield {"event": "ping", "data": "1"}
                continue
            yield msg
            if msg.get("event") in {"done", "error"}:
                break

    return EventSourceResponse(event_gen())


@app.get("/clips/{filename}")
async def get_clip(filename: str):
    safe = Path(filename).name  # strip any path traversal
    path = settings.clip_dir / safe
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path, media_type="video/mp4")


# ─── settings page ────────────────────────────────────────────────────────────

@app.get("/settings", response_class=HTMLResponse)
async def settings_page(request: Request):
    return templates.TemplateResponse(request, "settings.html", {})


@app.get("/api/settings")
async def get_settings():
    """Current settings with API keys masked ('set' or '')."""
    return JSONResponse(settings_store.public_view())


@app.post("/api/settings")
async def post_settings(request: Request):
    payload = await request.json()
    if not isinstance(payload, dict):
        raise HTTPException(400, "expected an object")
    return JSONResponse(settings_store.save(payload))


# ─── pipeline driver ──────────────────────────────────────────────────────────

async def _run_job(job_id: str) -> None:
    """Run the graph in a thread (LangGraph nodes are sync) and stream events."""
    queue = JOB_EVENTS[job_id]
    state = JOBS[job_id]

    async def emit(event: str, data: dict) -> None:
        await queue.put({"event": event, "data": json.dumps(data)})

    await emit("update", _serialisable(state))

    try:
        # LangGraph .stream gives us per-node state after each step
        loop = asyncio.get_running_loop()

        def _drive():
            results = []
            for chunk in GRAPH.stream(state, stream_mode="values"):
                results.append(chunk)
            return results

        # We can't await a sync generator across the loop boundary cleanly,
        # so just run the whole thing in a thread, polling JOBS in between.
        def _run_sync():
            for chunk in GRAPH.stream(state, stream_mode="values"):
                JOBS[job_id] = chunk
                # Cross-thread emit
                asyncio.run_coroutine_threadsafe(
                    emit("update", _serialisable(chunk)), loop
                )

        await loop.run_in_executor(None, _run_sync)

        await emit("done", _serialisable(JOBS[job_id]))
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc()
        JOBS[job_id]["error"] = f"{e}\n{tb}"
        JOBS[job_id]["status"] = "error"
        await emit("error", _serialisable(JOBS[job_id]))


def _serialisable(state: GraphState) -> dict:
    """Trim large fields and rewrite paths to URLs for the UI."""
    out = dict(state)
    # Trim transcript to len for the wire (UI doesn't need the full text)
    if "transcript" in out:
        out["transcript_count"] = len(out["transcript"])
        out.pop("transcript", None)
    # Rewrite clip output_path to a public URL
    if "clips" in out:
        out["clips"] = [
            {**c, "url": f"/clips/{Path(c['output_path']).name}" if c.get("output_path") else None}
            for c in out["clips"]
        ]
    return out
