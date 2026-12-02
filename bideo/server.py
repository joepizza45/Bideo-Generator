"""FastAPI web server: REST API + the single-page studio UI."""

from __future__ import annotations

import io
import logging
import os
import secrets
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi import Request
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field, ValidationError

from . import __version__
from .engine import Engine
from .jobs import JobManager
from .models import ASPECT_RATIOS, MODELS
from .prompting import CAMERAS, STYLES, enhance
from .schemas import GenerateParams

log = logging.getLogger("bideo.server")

WEB_DIR = Path(__file__).parent / "web"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


class EnhanceBody(BaseModel):
    prompt: str = Field("", max_length=4000)
    style: str = "cinematic"
    camera: str = "auto"
    mode: str = "t2v"
    method: str = "smart"


def default_output_dir() -> Path:
    return Path(os.environ.get("BIDEO_OUTPUT_DIR") or Path.cwd() / "outputs")


def create_app(output_dir: Path | None = None, engine: Engine | None = None) -> FastAPI:
    output_dir = Path(output_dir or default_output_dir()).resolve()
    engine = engine or Engine()
    jobs = JobManager(engine, output_dir)

    app = FastAPI(title="Bideo", version=__version__, docs_url="/api/docs", redoc_url=None)
    app.state.engine = engine
    app.state.jobs = jobs

    token = os.environ.get("BIDEO_TOKEN", "")
    if token:
        # Optional access token, used when the studio is shared through a public tunnel
        # (e.g. from the free Colab/Kaggle notebook). Open once with ?token=... to get a cookie.
        @app.middleware("http")
        async def require_token(request: Request, call_next: Any) -> Any:
            supplied = (
                request.query_params.get("token")
                or request.cookies.get("bideo_token")
                or request.headers.get("x-bideo-token")
                or ""
            )
            if not secrets.compare_digest(supplied.encode(), token.encode()):
                return PlainTextResponse(
                    "This Bideo studio is private. Open it with the full link that includes ?token=...",
                    status_code=401,
                )
            response = await call_next(request)
            if request.query_params.get("token"):
                response.set_cookie("bideo_token", token, httponly=True, samesite="lax", max_age=7 * 86400)
            return response

    # Probe the GPU in the background so the first page load is snappy.
    threading.Thread(target=engine.hw.info, daemon=True).start()

    def get_job_or_404(job_id: str) -> Any:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Video not found")
        return job

    @app.get("/api/system")
    def system() -> dict[str, Any]:
        info = engine.hw.info()
        auto = engine.auto_models()
        models = []
        for spec in MODELS.values():
            m = spec.public()
            if spec.family == "preview":
                m["available"], m["fit"] = True, "any"
            else:
                m["available"] = info["ai_ready"]
                vram = info["vram_gb"]
                m["fit"] = (
                    "full" if vram >= spec.full_vram_gb else "offload" if vram >= spec.min_vram_gb else "slow"
                ) if info["device"] == "cuda" else ("unknown" if info["ai_ready"] else "unavailable")
            models.append(m)
        return {
            "version": __version__,
            "hardware": info,
            "loaded": engine.diffusers.loaded(),
            "auto": auto,
            "models": models,
            "styles": {k: v["label"] for k, v in STYLES.items()},
            "cameras": {k: v["label"] for k, v in CAMERAS.items()},
            "aspects": list(ASPECT_RATIOS),
            "queue": jobs.queue_size(),
        }

    @app.get("/api/jobs")
    def list_jobs() -> dict[str, Any]:
        return {"jobs": [jobs.snapshot(j) for j in jobs.list()]}

    @app.post("/api/jobs")
    def create_jobs(params: str = Form("{}"), image: UploadFile | None = File(None)) -> dict[str, Any]:
        try:
            p = GenerateParams.model_validate_json(params)
        except ValidationError as exc:
            err = exc.errors()[0]
            field = ".".join(str(x) for x in err.get("loc", ())) or "params"
            raise HTTPException(422, f"{field}: {err.get('msg', 'invalid value')}") from None
        img = None
        if image is not None and image.filename:
            data = image.file.read(MAX_UPLOAD_BYTES + 1)
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Image is too large (25 MB max).")
            try:
                img = Image.open(io.BytesIO(data))
                img.load()
                img = ImageOps.exif_transpose(img).convert("RGB")
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
                raise HTTPException(400, "That file isn't an image Bideo can read (use JPG, PNG or WebP).") from None
        try:
            created = jobs.submit(p, img)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        return {"jobs": [jobs.snapshot(j) for j in created]}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        return jobs.snapshot(get_job_or_404(job_id))

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        get_job_or_404(job_id)
        return jobs.snapshot(jobs.cancel(job_id))

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict[str, Any]:
        get_job_or_404(job_id)
        jobs.delete(job_id)
        return {"deleted": job_id}

    @app.post("/api/enhance")
    def enhance_prompt(body: EnhanceBody) -> dict[str, Any]:
        style = body.style if body.style in STYLES else "cinematic"
        camera = body.camera if body.camera in CAMERAS else "auto"
        mode = "i2v" if body.mode == "i2v" else "t2v"
        method = body.method if body.method in ("smart", "ai") else "smart"
        if method == "ai" and not engine.gpu_lock.acquire(blocking=False):
            text, used = enhance(body.prompt, style, camera, mode, "smart")
            return {"prompt": text, "method": used, "note": "GPU is busy rendering, so the quick enhancer was used."}
        try:
            text, used = enhance(body.prompt, style, camera, mode, method)
        finally:
            if method == "ai":
                engine.gpu_lock.release()
        return {"prompt": text, "method": used}

    @app.post("/api/unload")
    def unload() -> dict[str, Any]:
        if not engine.gpu_lock.acquire(blocking=False):
            raise HTTPException(409, "A video is rendering; try again when it finishes.")
        try:
            engine.diffusers.unload()
        finally:
            engine.gpu_lock.release()
        return {"loaded": None}

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    app.mount("/files", StaticFiles(directory=output_dir), name="files")
    return app
