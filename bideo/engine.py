"""Generation engine: hardware detection, render planning and the two backends.

* :class:`DiffusersBackend` runs real open-weight video diffusion models
  (Wan, LTX-Video) through Hugging Face ``diffusers`` on your GPU.
* :class:`PreviewBackend` needs no GPU or AI model. It animates an input image
  with camera moves (or draws an abstract placeholder for text prompts) so the
  whole app can be tried and tested on any computer.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import logging
import math
import os
import textwrap
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .models import ASPECT_RATIOS, MODELS, ModelSpec, auto_model, get_model, resolve_frames, resolve_size
from .schemas import GenerateParams
from .video_io import fit_image, to_uint8_frames

log = logging.getLogger("bideo.engine")

ProgressFn = Callable[[int, int], None]
StageFn = Callable[[str], None]


class Cancelled(Exception):
    """Raised inside the sampling loop when the user cancels a job."""


@dataclass
class RenderPlan:
    model: str
    mode: str  # "t2v" | "i2v"
    prompt: str
    negative_prompt: str
    width: int
    height: int
    num_frames: int
    fps: int
    steps: int
    guidance: float
    seed: int
    camera: str = "auto"
    image: Image.Image | None = field(default=None, repr=False)  # fitted to width x height
    source_image: Image.Image | None = field(default=None, repr=False)  # original upload

    @property
    def seconds(self) -> float:
        return round(self.num_frames / self.fps, 2)

    def public(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "mode": self.mode,
            "width": self.width,
            "height": self.height,
            "num_frames": self.num_frames,
            "fps": self.fps,
            "seconds": self.seconds,
            "steps": self.steps,
            "guidance": self.guidance,
            "seed": self.seed,
            "negative_prompt": self.negative_prompt,
        }


# --------------------------------------------------------------------------- hardware


def system_ram_gb() -> float:
    """Total physical memory in GB (0 if unknown)."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except (ValueError, OSError, AttributeError):
        pass
    try:  # Windows
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong)
                for name in ("total", "avail", "page_total", "page_avail", "virt_total", "virt_avail", "ext")
            ]

        stat = MemoryStatus()
        stat.dwLength = ctypes.sizeof(stat)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))  # type: ignore[attr-defined]
        return stat.total / 1024**3
    except Exception:  # noqa: BLE001
        return 0.0


class Hardware:
    """Lazily probes torch / CUDA / MPS once and caches the answer."""

    def __init__(self) -> None:
        self._info: dict[str, Any] | None = None
        self._lock = threading.Lock()

    def info(self) -> dict[str, Any]:
        with self._lock:
            if self._info is None:
                self._info = self._probe()
            return self._info

    @staticmethod
    def _probe() -> dict[str, Any]:
        info: dict[str, Any] = {
            "torch": None,
            "diffusers": None,
            "device": "cpu",
            "gpu": None,
            "vram_gb": 0.0,
            "bf16": False,
            "ram_gb": round(system_ram_gb(), 1),
            "low_ram": False,
            "ai_ready": False,
            "notes": [],
        }
        try:
            import torch
        except ImportError:
            info["notes"].append(
                "The AI engine (PyTorch + diffusers) is not installed, so only Preview mode is "
                "available. Run the installer or see README → Install to enable real AI video."
            )
            return info
        except Exception as exc:  # noqa: BLE001 - e.g. broken CUDA DLLs on Windows
            info["notes"].append(f"PyTorch is installed but failed to load ({exc}). Reinstall it with the installer.")
            return info
        info["torch"] = torch.__version__
        forced = os.environ.get("BIDEO_DEVICE", "").lower()
        if forced != "cpu" and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info.update(
                device="cuda",
                gpu=props.name,
                vram_gb=round(props.total_memory / 1024**3, 1),
                bf16=props.major >= 8,
            )
        elif forced != "cpu" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            try:
                total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
            except (ValueError, OSError, AttributeError):
                total = 16.0
            info.update(device="mps", gpu="Apple Silicon (unified memory)", vram_gb=round(total * 0.7, 1))
            info["notes"].append("Apple Silicon support is experimental and much slower than an NVIDIA GPU.")
        try:
            import diffusers

            info["diffusers"] = diffusers.__version__
        except ImportError:
            info["notes"].append("diffusers is not installed: pip install -r requirements-ai.txt")
        # Low-RAM mode keeps the huge text encoder out of system RAM (e.g. free Colab: ~12 GB RAM).
        low_ram = os.environ.get("BIDEO_LOW_RAM", "auto").lower()
        info["low_ram"] = low_ram in ("1", "true", "yes", "on") or (
            low_ram == "auto" and info["device"] == "cuda" and 0 < info["ram_gb"] < 14
        )
        allow_cpu = os.environ.get("BIDEO_ALLOW_CPU") == "1"
        info["ai_ready"] = bool(info["diffusers"]) and (info["device"] != "cpu" or allow_cpu)
        if info["diffusers"] and info["device"] == "cpu" and not allow_cpu:
            info["notes"].append(
                "No GPU detected. AI models would take hours per clip on a CPU, so only Preview "
                "mode is enabled. Use the free Google Colab / Kaggle notebook for a free GPU, or "
                "set BIDEO_ALLOW_CPU=1 if you really want to try."
            )
        return info


# --------------------------------------------------------------------------- diffusers


def transformers_dtype(dtype: Any) -> dict[str, Any]:
    """`dtype=` on transformers >= 4.56, `torch_dtype=` on older releases."""
    import transformers
    from packaging.version import Version

    new = Version(transformers.__version__.split("+")[0]) >= Version("4.56")
    return {"dtype": dtype} if new else {"torch_dtype": dtype}


class DiffusersBackend:
    """Runs open-weight video diffusion pipelines. Keeps one pipeline resident."""

    def __init__(self, hw: Hardware) -> None:
        self.hw = hw
        self._pipe: Any = None
        self._key: tuple[str, str, bool] | None = None
        self.offload: str | None = None

    def loaded(self) -> dict[str, Any] | None:
        if self._key is None:
            return None
        return {"model": self._key[0], "mode": self._key[1], "low_ram": self._key[2], "offload": self.offload}

    @staticmethod
    def _from_pretrained(cls: Any, repo: str, **kwargs: Any) -> Any:
        # `torch_dtype` works on every diffusers release we support (<1.0); newer ones merely warn.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*torch_dtype.*")
            return cls.from_pretrained(repo, **kwargs)

    def _dtype(self) -> Any:
        import torch

        forced = os.environ.get("BIDEO_DTYPE")
        if forced:
            return getattr(torch, forced)
        info = self.hw.info()
        if info["device"] == "cuda":
            return torch.bfloat16 if info["bf16"] else torch.float16
        if info["device"] == "mps":
            return torch.float16
        return torch.float32

    def unload(self) -> None:
        if self._pipe is None:
            return
        try:
            self._pipe.maybe_free_model_hooks()
        except Exception:  # noqa: BLE001
            pass
        self._pipe = None
        self._key = None
        self.offload = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _load(self, spec: ModelSpec, mode: str, low_ram: bool) -> Any:
        key = (spec.key, mode, low_ram)
        if self._key == key:
            return self._pipe
        self.unload()

        import diffusers
        import torch

        ref = spec.ref(mode)
        cls = getattr(diffusers, ref.pipeline, None)
        if cls is None:
            raise RuntimeError(
                f"Your diffusers {diffusers.__version__} has no {ref.pipeline}. "
                "Upgrade it with: pip install -U diffusers"
            )
        kwargs: dict[str, Any] = {"torch_dtype": self._dtype()}
        if low_ram:  # prompts are encoded separately (see _encode_prompts)
            kwargs.update(text_encoder=None, tokenizer=None)
        if spec.family == "wan":
            # The Wan VAE is numerically sensitive; the reference setup keeps it in float32.
            kwargs["vae"] = self._from_pretrained(
                diffusers.AutoencoderKLWan, ref.repo, subfolder="vae", torch_dtype=torch.float32
            )
            if ref.image_encoder_fp32:
                from transformers import CLIPVisionModel

                kwargs["image_encoder"] = CLIPVisionModel.from_pretrained(
                    ref.repo, subfolder="image_encoder", **transformers_dtype(torch.float32)
                )
        log.info("Loading %s (%s) from %s", spec.name, mode, ref.repo)
        pipe = self._from_pretrained(cls, ref.repo, **kwargs)
        self._place(pipe, spec, low_ram)
        try:
            pipe.set_progress_bar_config(disable=True)
        except Exception:  # noqa: BLE001
            pass
        self._pipe, self._key = pipe, key
        return pipe

    @staticmethod
    def _enable_vae_tiling(pipe: Any) -> None:
        vae = getattr(pipe, "vae", None)
        if vae is not None and hasattr(vae, "enable_tiling"):
            try:
                vae.enable_tiling()
            except Exception:  # noqa: BLE001 - tiling is an optional memory saver
                pass

    def _place(self, pipe: Any, spec: ModelSpec, low_ram: bool = False) -> None:
        info = self.hw.info()
        device = info["device"]
        if device != "cuda":
            pipe.to(device)
            self.offload = "none"
            self._enable_vae_tiling(pipe)  # CPU / Apple Silicon share system memory: decode in tiles
            return
        mode = os.environ.get("BIDEO_OFFLOAD", "auto").lower()
        vram = info["vram_gb"]
        if mode == "auto":
            full = spec.full_vram_gb - (spec.text_encoder_gb if low_ram else 0)
            if vram >= full:
                mode = "none"
            elif vram >= spec.min_vram_gb:
                mode = "model"
            else:
                mode = "sequential"
        if mode == "none":
            pipe.to("cuda")
        elif mode == "model":
            pipe.enable_model_cpu_offload()
        else:
            pipe.enable_sequential_cpu_offload()
        if mode != "none" or vram < 24:
            self._enable_vae_tiling(pipe)
        self.offload = mode
        log.info("Placed pipeline on GPU with offload=%s (%.1f GB VRAM)", mode, info["vram_gb"])

    @staticmethod
    def _model_index(repo: str) -> dict[str, Any]:
        if os.path.isdir(repo):
            path = Path(repo) / "model_index.json"
        else:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(repo, "model_index.json"))
        return json.loads(path.read_text())

    def _encode_prompts(self, spec: ModelSpec, plan: RenderPlan) -> dict[str, Any]:
        """Low-RAM mode: load ONLY the text encoder (straight onto the GPU), encode, free it."""
        import diffusers
        import torch
        import transformers

        ref = spec.ref(plan.mode)
        cls = getattr(diffusers, ref.pipeline)
        device = self.hw.info()["device"]
        te_cls = getattr(transformers, self._model_index(ref.repo)["text_encoder"][1])
        te_kwargs = transformers_dtype(self._dtype())
        if device == "cuda":
            te_kwargs["device_map"] = {"": 0}  # stream weights to the GPU, never filling system RAM
        text_encoder = te_cls.from_pretrained(ref.repo, subfolder="text_encoder", **te_kwargs)
        if device != "cuda":
            text_encoder.to(device)
        tokenizer = transformers.AutoTokenizer.from_pretrained(ref.repo, subfolder="tokenizer")
        try:
            init = inspect.signature(cls.__init__).parameters
            components = {n: None for n, p in init.items() if n != "self" and p.default is inspect.Parameter.empty}
            components.update(tokenizer=tokenizer, text_encoder=text_encoder)
            encoder = cls(**components)
            call_params = inspect.signature(cls.__call__).parameters
            enc_params = inspect.signature(encoder.encode_prompt).parameters
            kwargs: dict[str, Any] = {
                "prompt": plan.prompt,
                "negative_prompt": plan.negative_prompt,
                "do_classifier_free_guidance": plan.guidance > 1.0,
                "num_videos_per_prompt": 1,
                "device": torch.device(device),
            }
            if "max_sequence_length" in call_params:  # match what the full pipeline would use
                kwargs["max_sequence_length"] = call_params["max_sequence_length"].default
            kwargs = {k: v for k, v in kwargs.items() if k in enc_params}
            with torch.inference_mode():
                out = encoder.encode_prompt(**kwargs)
            names = (
                ["prompt_embeds", "negative_prompt_embeds"]
                if len(out) == 2
                else ["prompt_embeds", "prompt_attention_mask", "negative_prompt_embeds", "negative_prompt_attention_mask"]
            )
            return {n: t for n, t in zip(names, out) if t is not None}
        finally:
            del text_encoder
            components = encoder = None  # noqa: F841 - drop references so the weights can be freed
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def generate(
        self, plan: RenderPlan, spec: ModelSpec, on_progress: ProgressFn, cancel: threading.Event, on_stage: StageFn
    ) -> np.ndarray:
        import torch

        info = self.hw.info()
        low_ram = bool(info["low_ram"])
        embeds: dict[str, Any] = {}
        if low_ram:
            if self._pipe is not None and self._key != (spec.key, plan.mode, True):
                self.unload()
            gpu_resident = self._pipe is not None and self.offload == "none" and info["device"] == "cuda"
            if gpu_resident:  # make room for the text encoder
                self._pipe.to("cpu")
                torch.cuda.empty_cache()
            on_stage("Encoding prompt (low-RAM mode)")
            embeds = self._encode_prompts(spec, plan)
            if cancel.is_set():
                raise Cancelled()

        on_stage("Loading model (the first run downloads the weights, which can take a while)")
        pipe = self._load(spec, plan.mode, low_ram)
        if low_ram and self.offload == "none" and info["device"] == "cuda":
            pipe.to("cuda")
        if cancel.is_set():
            raise Cancelled()
        ref = spec.ref(plan.mode)
        total = plan.steps

        def callback(_pipe: Any, step: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
            if cancel.is_set():
                raise Cancelled()
            on_progress(min(step + 1, total), total)
            return cb_kwargs

        kwargs: dict[str, Any] = {
            "prompt": plan.prompt,
            "negative_prompt": plan.negative_prompt,
            "height": plan.height,
            "width": plan.width,
            "num_frames": plan.num_frames,
            "num_inference_steps": plan.steps,
            "guidance_scale": plan.guidance,
            "generator": torch.Generator(device="cpu").manual_seed(plan.seed),
            "output_type": "np",
            "callback_on_step_end": callback,
        }
        if plan.mode == "i2v":
            kwargs["image"] = plan.image
        if embeds:
            del kwargs["prompt"], kwargs["negative_prompt"]
            kwargs.update(embeds)
        kwargs.update(ref.extra)
        params = inspect.signature(pipe.__call__).parameters
        if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            dropped = sorted(set(kwargs) - set(params))
            if dropped:
                log.info("Pipeline does not accept %s; skipping", dropped)
            kwargs = {k: v for k, v in kwargs.items() if k in params}

        on_stage("Generating")
        on_progress(0, total)
        try:
            with torch.inference_mode():
                out = pipe(**kwargs)
        except torch.cuda.OutOfMemoryError as exc:
            self.unload()
            raise RuntimeError(
                "Ran out of GPU memory. Try Draft quality, a shorter duration or a smaller model. "
                "You can also start Bideo with BIDEO_OFFLOAD=sequential (slower, uses far less VRAM)."
            ) from exc
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        frames = out.frames
        if isinstance(frames, (list, tuple)) or (hasattr(frames, "ndim") and frames.ndim == 5):
            frames = frames[0]
        return to_uint8_frames(frames)


# --------------------------------------------------------------------------- preview


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _smooth_noise(n: int, seed: int, knots: int = 6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-1, 1, knots + 1)
    xs = np.linspace(0, knots, n)
    i = np.minimum(xs.astype(int), knots - 1)
    t = xs - i
    t = t * t * (3 - 2 * t)
    return pts[i] * (1 - t) + pts[i + 1] * t


class PreviewBackend:
    """No-AI stand-in so the full app works on any machine (and in tests)."""

    def __init__(self) -> None:
        self.frame_delay = float(os.environ.get("BIDEO_PREVIEW_DELAY", "0.015"))

    def generate(
        self, plan: RenderPlan, spec: ModelSpec, on_progress: ProgressFn, cancel: threading.Event, on_stage: StageFn
    ) -> np.ndarray:
        on_stage("Rendering preview")
        n, w, h = plan.num_frames, plan.width, plan.height
        total = plan.steps
        on_progress(0, total)
        if plan.image is not None:
            src = fit_image(plan.source_image or plan.image, w * 2, h * 2)
            frame_fn = self._camera_frames(src, w, h, n, plan.camera, plan.seed)
        else:
            frame_fn = self._abstract_frames(plan.prompt, w, h, n, plan.seed)
        frames = np.empty((n, h, w, 3), dtype=np.uint8)
        for i in range(n):
            if cancel.is_set():
                raise Cancelled()
            frames[i] = frame_fn(i)
            on_progress(max(1, math.ceil((i + 1) / n * total)), total)
            if self.frame_delay:
                time.sleep(self.frame_delay)
        return frames

    @staticmethod
    def _camera_frames(src: Image.Image, w: int, h: int, n: int, camera: str, seed: int) -> Callable[[int], np.ndarray]:
        sw, sh = src.size
        jx, jy = _smooth_noise(n, seed), _smooth_noise(n, seed + 1)

        def path(i: int) -> tuple[float, float, float]:
            t = i / max(1, n - 1)
            e = t * t * (3 - 2 * t)
            if camera == "pull_out":
                return 1.22 - 0.22 * e, 0.0, 0.0
            if camera == "pan_left":
                return 1.18, 0.5 - e, 0.0
            if camera == "pan_right":
                return 1.18, e - 0.5, 0.0
            if camera == "tilt_up":
                return 1.18, 0.0, 0.5 - e
            if camera == "orbit":
                return 1.15 + 0.05 * math.sin(math.pi * t), 0.45 * math.sin(math.pi * (t - 0.5)), 0.0
            if camera == "tracking":
                return 1.15, e - 0.5, 0.05 * math.sin(6 * math.pi * t)
            if camera == "drone":
                return 1.0 + 0.3 * e, 0.0, 0.35 - 0.35 * e
            if camera == "handheld":
                return 1.1, 0.35 * jx[i], 0.35 * jy[i]
            if camera == "static":
                return 1.02 + 0.02 * math.sin(math.pi * t), 0.0, 0.0
            return 1.0 + 0.22 * e, 0.0, 0.0  # auto / push_in

        def frame(i: int) -> np.ndarray:
            s, dx, dy = path(i)
            bw, bh = sw / s, sh / s
            x0 = (sw - bw) * (0.5 + max(-0.5, min(0.5, dx)))
            y0 = (sh - bh) * (0.5 + max(-0.5, min(0.5, dy)))
            img = src.resize((w, h), Image.BICUBIC, box=(x0, y0, x0 + bw, y0 + bh))
            return np.asarray(img)

        return frame

    @staticmethod
    def _abstract_frames(prompt: str, w: int, h: int, n: int, seed: int) -> Callable[[int], np.ndarray]:
        digest = hashlib.sha256(f"{prompt}|{seed}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        palette = rng.uniform(0.15, 0.95, size=(3, 3)).astype(np.float32)
        freqs = rng.uniform(2.0, 5.0, size=3)
        sw, sh = max(16, w // 4), max(16, h // 4)
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        xx /= sw
        yy /= sh

        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        big, small = _font(max(14, h // 22)), _font(max(11, h // 34))
        draw.rounded_rectangle((16, 16, 16 + w // 3, 16 + h // 13), radius=h // 40, fill=(0, 0, 0, 120))
        draw.text((28, 20 + h // 80), "PREVIEW · no AI model", font=small, fill=(255, 255, 255, 230))
        lines = textwrap.wrap(prompt, width=max(20, int((w - 56) / (max(14, h // 22) * 0.55))))
        if len(lines) > 3:
            lines = lines[:3]
            lines[-1] = lines[-1].rstrip(" .,") + "…"
        caption = "\n".join(lines)
        if caption:
            draw.multiline_text((28, h - h // 4), caption, font=big, fill=(255, 255, 255, 235), spacing=6)

        def frame(i: int) -> np.ndarray:
            t = i / 24.0
            v1 = np.sin(xx * freqs[0] * math.pi + t * 0.9)
            v2 = np.sin(yy * freqs[1] * math.pi - t * 0.6 + xx * 2)
            v3 = np.sin((xx + yy) * freqs[2] * math.pi + t * 1.3)
            a = (v1 + v2 + 2) / 4
            b = (v3 + 1) / 2
            rgb = (
                palette[0] * a[..., None] * (1 - b[..., None])
                + palette[1] * b[..., None]
                + palette[2] * (1 - a[..., None]) * 0.6
            )
            rgb *= 0.55 + 0.45 * (1 - yy[..., None])  # gentle vignette toward the bottom
            small_img = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
            img = small_img.resize((w, h), Image.BICUBIC).convert("RGBA")
            img.alpha_composite(overlay)
            return np.asarray(img.convert("RGB"))

        return frame


# --------------------------------------------------------------------------- engine


class Engine:
    def __init__(self) -> None:
        self.hw = Hardware()
        self.diffusers = DiffusersBackend(self.hw)
        self.preview = PreviewBackend()
        self.gpu_lock = threading.Lock()

    def auto_models(self) -> dict[str, str]:
        info = self.hw.info()
        return {m: auto_model(m, info["vram_gb"], info["ai_ready"]) for m in ("t2v", "i2v")}

    def resolve_model(self, key: str, mode: str) -> ModelSpec:
        if key == "auto":
            key = self.auto_models()[mode]
        spec = get_model(key)
        if mode not in spec.modes:
            what = "an input image" if mode == "i2v" else "text only"
            raise ValueError(f"{spec.name} can't generate from {what}. Pick another model or 'Auto'.")
        if spec.family != "preview" and not self.hw.info()["ai_ready"]:
            raise ValueError(
                f"{spec.name} needs the AI engine and a GPU, which aren't available on this machine. "
                "Use 'Preview' to test the app, or run Bideo on a free Colab/Kaggle GPU (see README)."
            )
        return spec

    def plan(self, model_key: str, p: GenerateParams, prompt: str, image: Image.Image | None) -> RenderPlan:
        spec = get_model(model_key)
        mode = "i2v" if image is not None else "t2v"
        ref = spec.ref(mode)
        if p.aspect_ratio == "auto":
            aspect = image.width / image.height if image is not None else spec.base_size[0] / spec.base_size[1]
        else:
            aspect = ASPECT_RATIOS[p.aspect_ratio]
        width, height = resolve_size(spec, aspect)
        negative = p.negative_prompt.strip() if p.negative_prompt and p.negative_prompt.strip() else spec.negative_prompt
        return RenderPlan(
            model=spec.key,
            mode=mode,
            prompt=prompt,
            negative_prompt=negative,
            width=width,
            height=height,
            num_frames=resolve_frames(spec, p.duration),
            fps=spec.fps,
            steps=p.steps or spec.steps[p.quality],
            guidance=p.guidance if p.guidance is not None else ref.guidance,
            seed=int(p.seed) if p.seed is not None and p.seed >= 0 else 0,
            camera=p.camera,
            image=fit_image(image, width, height) if image is not None else None,
            source_image=image,
        )

    def generate(
        self, plan: RenderPlan, on_progress: ProgressFn, cancel: threading.Event, on_stage: StageFn
    ) -> np.ndarray:
        spec = MODELS[plan.model]
        backend = self.preview if spec.family == "preview" else self.diffusers
        return backend.generate(plan, spec, on_progress, cancel, on_stage)
