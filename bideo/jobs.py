"""Job queue: one GPU worker, persistent gallery on disk, progress + cancel."""

from __future__ import annotations

import json
import logging
import os
import queue
import random
import shutil
import threading
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .engine import Cancelled, Engine
from .models import MODELS
from .prompting import enhance
from .schemas import GenerateParams
from .video_io import read_video, resample_fps, save_poster, smooth_motion, write_video

log = logging.getLogger("bideo.jobs")

ACTIVE = ("queued", "running")
MAX_INPUT_SIDE = 2048


@dataclass
class Job:
    id: str
    created: float
    request: dict[str, Any]
    model: str
    model_name: str
    mode: str
    status: str = "queued"  # queued | running | done | failed | cancelled
    stage: str = "Waiting in queue"
    progress: float = 0.0
    step: int = 0
    total_steps: int = 0
    eta: float | None = None
    started: float | None = None
    finished: float | None = None
    final_prompt: str | None = None
    enhancer: str | None = None
    plan: dict[str, Any] | None = None
    input_image: str | None = None
    video: str | None = None
    poster: str | None = None
    seconds: float | None = None
    output_fps: float | None = None
    error: str | None = None
    warning: str | None = None
    _gen_started: float | None = field(default=None, repr=False)

    def public(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("_gen_started", None)
        return d


class JobManager:
    def __init__(self, engine: Engine, root: Path) -> None:
        self.engine = engine
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, Job] = {}
        self._cancel: dict[str, threading.Event] = {}
        self._lock = threading.RLock()
        self._queue: queue.Queue[str] = queue.Queue()
        self._load_existing()
        self._worker = threading.Thread(target=self._loop, name="bideo-worker", daemon=True)
        self._worker.start()

    # ------------------------------------------------------------------ public API

    def submit(self, p: GenerateParams, image: Image.Image | None = None) -> list[Job]:
        if p.extend_from:
            src = self.get(p.extend_from)
            if src is None or src.status != "done" or not src.video:
                raise ValueError("You can only extend a finished video.")
            mode = "i2v"
            model_key = p.model
            # By default keep extending with the same model so the look stays consistent.
            if model_key == "auto" and src.model in MODELS and "i2v" in MODELS[src.model].modes:
                model_key = src.model
        else:
            mode = "i2v" if image is not None else "t2v"
            model_key = p.model
        if mode == "t2v" and not p.prompt.strip():
            raise ValueError("Describe the video you want, or add an image to animate.")
        spec = self.engine.resolve_model(model_key, mode)

        if image is not None:
            image = image.convert("RGB")
            image.thumbnail((MAX_INPUT_SIDE, MAX_INPUT_SIDE), Image.LANCZOS)

        base_seed = p.seed if p.seed is not None and p.seed >= 0 else random.randint(0, 2**31 - 1)
        created: list[Job] = []
        for i in range(p.count):
            job_id = uuid.uuid4().hex[:12]
            req = p.model_dump()
            req.update(seed=(base_seed + i) % 2**32, count=1)
            job = Job(
                id=job_id,
                created=time.time() + i * 1e-3,
                request=req,
                model=spec.key,
                model_name=spec.name,
                mode=mode,
            )
            jdir = self.root / job_id
            jdir.mkdir(parents=True)
            if image is not None:
                image.save(jdir / "input.png")
                job.input_image = self._url(job_id, "input.png")
            with self._lock:
                self._jobs[job_id] = job
                self._cancel[job_id] = threading.Event()
            self._persist(job)
            self._queue.put(job_id)
            created.append(job)
        return created

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def snapshot(self, job: Job) -> dict[str, Any]:
        with self._lock:
            return job.public()

    def queue_size(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.status in ACTIVE)

    def cancel(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status in ACTIVE:
                self._cancel.setdefault(job_id, threading.Event()).set()
                if job.status == "queued":
                    job.status, job.stage, job.finished = "cancelled", "Cancelled", time.time()
                    self._persist(job)
            return job

    def delete(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.pop(job_id, None)
            if job is None:
                return False
            running = job.status == "running"
            ev = self._cancel.pop(job_id, None)
            if ev is not None:
                ev.set()
        if not running:  # a running job's folder is removed by the worker when it stops
            shutil.rmtree(self.root / job_id, ignore_errors=True)
        return True

    def wait(self, job_id: str, timeout: float | None = None) -> Job:
        deadline = None if timeout is None else time.time() + timeout
        while True:
            job = self.get(job_id)
            if job is None or job.status not in ACTIVE:
                return job  # type: ignore[return-value]
            if deadline is not None and time.time() > deadline:
                raise TimeoutError(job_id)
            time.sleep(0.1)

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _url(job_id: str, name: str) -> str:
        return f"/files/{job_id}/{name}"

    def _persist(self, job: Job) -> None:
        jdir = self.root / job.id
        if not jdir.exists():
            return
        with self._lock:
            data = json.dumps(job.public(), indent=2)
        tmp = jdir / "job.json.tmp"
        tmp.write_text(data)
        os.replace(tmp, jdir / "job.json")

    def _load_existing(self) -> None:
        for path in sorted(self.root.glob("*/job.json")):
            try:
                data = json.loads(path.read_text())
                known = {k: v for k, v in data.items() if k in Job.__dataclass_fields__ and not k.startswith("_")}
                job = Job(**known)
            except Exception as exc:  # noqa: BLE001
                log.warning("Skipping unreadable job %s: %s", path, exc)
                continue
            if job.status in ACTIVE:
                job.status, job.stage = "failed", "Interrupted"
                job.error = "Interrupted because Bideo was restarted. Use Reuse to run it again."
            self._jobs[job.id] = job
            self._persist(job)

    def _set(self, job: Job, persist: bool = True, **changes: Any) -> None:
        with self._lock:
            for k, v in changes.items():
                setattr(job, k, v)
        if persist:
            self._persist(job)

    def _loop(self) -> None:
        while True:
            job_id = self._queue.get()
            job = self.get(job_id)
            if job is None or job.status != "queued":
                continue
            try:
                self._run(job)
            except Cancelled:
                self._set(job, status="cancelled", stage="Cancelled", finished=time.time(), eta=None)
            except Exception as exc:  # noqa: BLE001
                log.error("Job %s failed:\n%s", job_id, traceback.format_exc())
                self._set(job, status="failed", stage="Failed", error=str(exc) or type(exc).__name__, finished=time.time(), eta=None)
            finally:
                with self._lock:
                    deleted = job_id not in self._jobs
                    self._cancel.pop(job_id, None)
                if deleted:
                    shutil.rmtree(self.root / job_id, ignore_errors=True)

    def _run(self, job: Job) -> None:
        cancel = self._cancel.setdefault(job.id, threading.Event())
        if cancel.is_set():
            raise Cancelled()
        p = GenerateParams(**job.request)
        jdir = self.root / job.id
        self._set(job, status="running", stage="Preparing", started=time.time())

        image: Image.Image | None = None
        src_frames: np.ndarray | None = None
        src_fps = 0.0
        if p.extend_from:
            src = self.get(p.extend_from)
            src_dir = self.root / p.extend_from
            src_path = src_dir / "raw.mp4" if (src_dir / "raw.mp4").exists() else src_dir / "video.mp4"
            if src is None or not src_path.exists():
                raise RuntimeError("The video being extended was deleted.")
            src_frames, src_fps = read_video(src_path)
            image = Image.fromarray(src_frames[-1])
            image.save(jdir / "input.png")
            self._set(job, input_image=self._url(job.id, "input.png"))
        elif (jdir / "input.png").exists():
            image = Image.open(jdir / "input.png").convert("RGB")
        mode = "i2v" if image is not None else "t2v"

        def on_stage(stage: str) -> None:
            if stage == "Generating" or stage == "Rendering preview":
                job._gen_started = time.time()
            self._set(job, stage=stage)

        def on_progress(step: int, total: int) -> None:
            eta = None
            if step > 0 and job._gen_started:
                eta = (time.time() - job._gen_started) / step * (total - step)
            self._set(job, persist=False, step=step, total_steps=total, progress=step / max(1, total), eta=eta)

        with self.engine.gpu_lock:
            if p.enhance != "off":
                on_stage("Enhancing prompt")
            prompt, used = enhance(p.prompt, p.style, p.camera, mode, p.enhance)
            if cancel.is_set():
                raise Cancelled()
            plan = self.engine.plan(job.model, p, prompt, image)
            self._set(job, final_prompt=prompt, enhancer=used, plan=plan.public())
            frames = self.engine.generate(plan, on_progress, cancel, on_stage)

        self._set(job, stage="Encoding video", eta=None)
        fps: float = plan.fps
        if src_frames is not None:
            new = frames
            sh, sw = src_frames.shape[1:3]
            if new.shape[1:3] != (sh, sw):
                new = np.stack([np.asarray(Image.fromarray(f).resize((sw, sh), Image.LANCZOS)) for f in new])
            new = resample_fps(new, plan.fps, src_fps)
            frames = np.concatenate([src_frames, new[1:]])  # first new frame == last source frame
            fps = src_fps

        final = jdir / "video.mp4"
        raw = jdir / "raw.mp4" if p.smooth else final
        write_video(frames, raw, fps)
        save_poster(frames, jdir / "poster.jpg")
        out_fps = fps
        warning = None
        if p.smooth:
            if cancel.is_set():
                raise Cancelled()
            target = int(min(60, round(fps * 2)))
            self._set(job, stage=f"Smoothing motion to {target} fps")
            try:
                smooth_motion(raw, final, target)
                out_fps = target
            except Exception as exc:  # noqa: BLE001
                log.warning("Motion smoothing failed: %s", exc)
                shutil.copyfile(raw, final)
                warning = "Motion smoothing failed, so the original frame rate was kept."
        self._set(
            job,
            status="done",
            stage="Done",
            progress=1.0,
            eta=None,
            finished=time.time(),
            video=self._url(job.id, "video.mp4") + f"?v={int(time.time())}",
            poster=self._url(job.id, "poster.jpg"),
            seconds=round(len(frames) / fps, 2),
            output_fps=out_fps,
            warning=warning,
        )
