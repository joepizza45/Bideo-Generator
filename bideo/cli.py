"""Command line interface.

    python -m bideo                      # start the studio at http://127.0.0.1:7860
    python -m bideo generate "a fox running through snow" --duration 5
    python -m bideo generate "she turns and smiles" --image photo.jpg
    python -m bideo models               # what will run on this machine
    python -m bideo download wan2.2-5b   # pre-fetch model weights
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import threading
import time
import webbrowser
from pathlib import Path

from .models import ASPECT_RATIOS, MODELS
from .prompting import CAMERAS, STYLES


def _apply_env_flags(args: argparse.Namespace) -> None:
    if getattr(args, "low_ram", False):
        os.environ["BIDEO_LOW_RAM"] = "1"
    if getattr(args, "token", None):
        os.environ["BIDEO_TOKEN"] = args.token


def _serve(args: argparse.Namespace) -> None:
    import uvicorn

    from .server import create_app

    app = create_app(Path(args.output) if args.output else None)
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{args.port}"
    print(f"\n  Bideo studio running at {url}\n  Press Ctrl+C to stop.\n")
    if args.open:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def _generate(args: argparse.Namespace) -> int:
    from PIL import Image

    from .engine import Engine
    from .jobs import JobManager
    from .schemas import GenerateParams

    image = Image.open(args.image).convert("RGB") if args.image else None
    params = GenerateParams(
        prompt=args.prompt or "",
        negative_prompt=args.negative,
        model=args.model,
        aspect_ratio=args.aspect or ("auto" if image is not None else "16:9"),
        duration=args.duration,
        quality=args.quality,
        style=args.style,
        camera=args.camera,
        enhance=args.enhance,
        seed=args.seed,
        guidance=args.guidance,
        steps=args.steps,
        smooth=args.smooth,
    )
    out_root = Path(args.output_dir or "outputs")
    manager = JobManager(Engine(), out_root)
    try:
        (job,) = manager.submit(params, image)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Model: {job.model_name}  ·  job {job.id}")
    last = ""
    while True:
        job = manager.get(job.id)
        line = job.stage
        if job.total_steps:
            line += f"  {job.step}/{job.total_steps}"
            if job.eta:
                line += f"  ~{int(job.eta)}s left"
        if line != last:
            print(f"  {line}", flush=True)
            last = line
        if job.status not in ("queued", "running"):
            break
        time.sleep(0.5)
    if job.status != "done":
        print(f"error: {job.error or job.status}", file=sys.stderr)
        return 1
    src = out_root / job.id / "video.mp4"
    dest = Path(args.out) if args.out else src
    if args.out:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    plan = job.plan or {}
    print(f"\nSaved {dest}  ({plan.get('width')}x{plan.get('height')}, {job.seconds}s, seed {plan.get('seed')})")
    print(f"Prompt used: {job.final_prompt}")
    return 0


def _models(_: argparse.Namespace) -> None:
    from .engine import Engine

    engine = Engine()
    info = engine.hw.info()
    auto = engine.auto_models()
    gpu = f"{info['gpu']} ({info['vram_gb']} GB)" if info["gpu"] else "none"
    print(f"\nDevice: {info['device']}   GPU: {gpu}   torch: {info['torch'] or 'not installed'}"
          f"   diffusers: {info['diffusers'] or 'not installed'}")
    for note in info["notes"]:
        print(f"  note: {note}")
    print(f"Auto picks: text→video = {auto['t2v']}, image→video = {auto['i2v']}\n")
    print(f"  {'key':<16}{'modes':<10}{'VRAM (offload/full)':<22}{'max len':<9}name")
    for spec in MODELS.values():
        modes = "+".join("T" if m == "t2v" else "I" for m in spec.modes)
        vram = "—" if spec.family == "preview" else f"{spec.min_vram_gb:g} / {spec.full_vram_gb:g} GB"
        print(f"  {spec.key:<16}{modes:<10}{vram:<22}{str(spec.max_seconds) + 's':<9}{spec.name}")
    print()


def _download(args: argparse.Namespace) -> int:
    try:
        from diffusers import DiffusionPipeline
    except ImportError:
        print("error: install the AI engine first (pip install -r requirements-ai.txt)", file=sys.stderr)
        return 2
    spec = MODELS.get(args.model)
    if spec is None or spec.family == "preview":
        print(f"error: choose one of {', '.join(k for k in MODELS if k != 'preview')}", file=sys.stderr)
        return 2
    for repo in sorted({r.repo for r in (spec.t2v, spec.i2v) if r and r.repo}):
        # Fetch only the diffusers components the pipeline loads. Some repos (e.g. LTX-Video)
        # also hold hundreds of GB of standalone checkpoints that Bideo never uses.
        print(f"Downloading {repo} (pipeline files only) ...")
        path = DiffusionPipeline.download(repo)
        print(f"  cached at {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bideo", description="Free, local AI video generator.")
    sub = parser.add_subparsers(dest="command")

    s = sub.add_parser("serve", help="start the web studio (default)")
    s.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to allow other devices on your network")
    s.add_argument("--port", type=int, default=7860)
    s.add_argument("--open", action="store_true", help="open the studio in your browser")
    s.add_argument("--output", help="folder for generated videos (default ./outputs)")
    s.add_argument("--low-ram", action="store_true", help="keep the text encoder out of system RAM (for ~12-16 GB RAM machines)")
    s.add_argument("--token", help="require this access token (use when sharing through a tunnel)")

    g = sub.add_parser("generate", help="generate one video from the command line")
    g.add_argument("prompt", nargs="?", default="", help="what should happen in the video")
    g.add_argument("--image", help="start frame to animate (image-to-video)")
    g.add_argument("--model", default="auto", choices=["auto", *MODELS])
    g.add_argument("--aspect", choices=["auto", *ASPECT_RATIOS])
    g.add_argument("--duration", type=float, default=5.0, help="seconds (clamped to the model's max)")
    g.add_argument("--quality", default="standard", choices=["draft", "standard", "high"])
    g.add_argument("--style", default="cinematic", choices=list(STYLES))
    g.add_argument("--camera", default="auto", choices=list(CAMERAS))
    g.add_argument("--enhance", default="smart", choices=["off", "smart", "ai"])
    g.add_argument("--seed", type=int)
    g.add_argument("--negative", help="override the negative prompt")
    g.add_argument("--steps", type=int, help="override denoising steps")
    g.add_argument("--guidance", type=float, help="override guidance scale")
    g.add_argument("--smooth", action="store_true", help="interpolate to 2x frame rate")
    g.add_argument("--out", help="copy the finished MP4 here")
    g.add_argument("--output-dir", help="job folder root (default ./outputs)")
    g.add_argument("--low-ram", action="store_true", help="keep the text encoder out of system RAM")

    sub.add_parser("models", help="show models and what fits on this machine")

    d = sub.add_parser("download", help="pre-download a model's weights")
    d.add_argument("model", choices=[k for k in MODELS if k != "preview"])
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("serve", "generate", "models", "download", "-h", "--help"):
        argv = ["serve", *argv]  # `python -m bideo --port 8000` == `python -m bideo serve --port 8000`
    args = build_parser().parse_args(argv)
    _apply_env_flags(args)
    if args.command == "serve":
        _serve(args)
        return 0
    if args.command == "generate":
        return _generate(args)
    if args.command == "models":
        _models(args)
        return 0
    if args.command == "download":
        return _download(args)
    return 1
