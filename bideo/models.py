"""Catalog of the open-weight video models Bideo can run, plus sizing rules.

Every model here is downloaded once from Hugging Face (no account or token
needed) and then runs fully offline on your own GPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

# Negative prompts steer the sampler *away* from common failure modes. They
# lean hard toward realism: no cartoon/CGI look, no warping, no frozen frames.
WAN_NEGATIVE = (
    "blurry, out of focus, low quality, worst quality, low resolution, jpeg artifacts, "
    "compression artifacts, overexposed, underexposed, washed out colors, static, still image, "
    "frozen frame, flickering, jittery motion, morphing, warping, melting, distorted anatomy, "
    "deformed face, disfigured, extra fingers, fused fingers, malformed hands, extra limbs, "
    "duplicate subject, cartoon, anime, illustration, painting, drawing, CGI, 3d render, "
    "video game, plastic skin, text, subtitles, caption, watermark, logo"
)

LTX_NEGATIVE = (
    "worst quality, low quality, inconsistent motion, blurry, jittery, distorted, warping, "
    "morphing, deformed, low resolution, cartoon, CGI, 3d render, text, watermark, logo"
)


@dataclass(frozen=True)
class PipeRef:
    """One Hugging Face repo + the diffusers pipeline class that runs it."""

    repo: str | None
    pipeline: str
    guidance: float
    extra: dict[str, Any] = field(default_factory=dict)
    image_encoder_fp32: bool = False


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    tagline: str
    family: str  # "wan" | "ltx" | "preview"
    t2v: PipeRef | None
    i2v: PipeRef | None
    base_size: tuple[int, int]  # (width, height) for landscape output
    size_multiple: int  # width/height must be a multiple of this
    fps: int
    default_frames: int
    max_frames: int
    frame_step: int  # num_frames must be frame_step * k + 1
    steps: dict[str, int]  # quality preset -> denoising steps
    min_vram_gb: float  # runs with CPU offload at or above this
    full_vram_gb: float  # fits entirely on the GPU at or above this
    negative_prompt: str
    license: str
    homepage: str
    text_encoder_gb: float = 0.0  # VRAM the text encoder needs (freed early in low-RAM mode)

    @property
    def modes(self) -> list[str]:
        return [m for m, ref in (("t2v", self.t2v), ("i2v", self.i2v)) if ref is not None]

    def ref(self, mode: str) -> PipeRef:
        ref = self.t2v if mode == "t2v" else self.i2v
        if ref is None:
            raise ValueError(f"{self.name} does not support {'text' if mode == 't2v' else 'image'}-to-video")
        return ref

    @property
    def max_seconds(self) -> float:
        return round(self.max_frames / self.fps, 1)

    def public(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "tagline": self.tagline,
            "family": self.family,
            "modes": self.modes,
            "fps": self.fps,
            "base_size": list(self.base_size),
            "default_seconds": round(self.default_frames / self.fps, 1),
            "max_seconds": self.max_seconds,
            "min_vram_gb": self.min_vram_gb,
            "full_vram_gb": self.full_vram_gb,
            "license": self.license,
            "homepage": self.homepage,
            "repos": sorted({r.repo for r in (self.t2v, self.i2v) if r and r.repo}),
        }


MODELS: dict[str, ModelSpec] = {
    m.key: m
    for m in [
        ModelSpec(
            key="wan2.2-5b",
            name="Wan 2.2 · 5B",
            tagline="Best all-rounder · 720p · text & image · 16 GB+",
            family="wan",
            t2v=PipeRef("Wan-AI/Wan2.2-TI2V-5B-Diffusers", "WanPipeline", guidance=5.0),
            i2v=PipeRef("Wan-AI/Wan2.2-TI2V-5B-Diffusers", "WanImageToVideoPipeline", guidance=5.0),
            base_size=(1280, 704),
            size_multiple=32,
            fps=24,
            default_frames=121,
            max_frames=121,
            frame_step=4,
            steps={"draft": 20, "standard": 35, "high": 50},
            min_vram_gb=12,
            full_vram_gb=40,
            negative_prompt=WAN_NEGATIVE,
            license="Apache-2.0",
            text_encoder_gb=11.5,
            homepage="https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        ),
        ModelSpec(
            key="wan2.1-1.3b",
            name="Wan 2.1 · 1.3B",
            tagline="Low VRAM · 480p · text only · 8 GB+",
            family="wan",
            t2v=PipeRef("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "WanPipeline", guidance=5.0),
            i2v=None,
            base_size=(832, 480),
            size_multiple=16,
            fps=16,
            default_frames=81,
            max_frames=81,
            frame_step=4,
            steps={"draft": 20, "standard": 30, "high": 50},
            min_vram_gb=6,
            full_vram_gb=20,
            negative_prompt=WAN_NEGATIVE,
            license="Apache-2.0",
            text_encoder_gb=11.5,
            homepage="https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        ),
        ModelSpec(
            key="ltx-video",
            name="LTX-Video",
            tagline="Fastest · text & image · 8 GB+",
            family="ltx",
            t2v=PipeRef(
                "Lightricks/LTX-Video",
                "LTXPipeline",
                guidance=3.0,
                extra={"decode_timestep": 0.03, "decode_noise_scale": 0.025},
            ),
            i2v=PipeRef(
                "Lightricks/LTX-Video",
                "LTXImageToVideoPipeline",
                guidance=3.0,
                extra={"decode_timestep": 0.03, "decode_noise_scale": 0.025},
            ),
            base_size=(768, 512),
            size_multiple=32,
            fps=24,
            default_frames=121,
            max_frames=161,
            frame_step=8,
            steps={"draft": 20, "standard": 30, "high": 50},
            min_vram_gb=6,
            full_vram_gb=24,
            negative_prompt=LTX_NEGATIVE,
            license="LTX-Video license (see model card)",
            text_encoder_gb=9.5,
            homepage="https://huggingface.co/Lightricks/LTX-Video",
        ),
        ModelSpec(
            key="wan2.1-i2v-14b",
            name="Wan 2.1 · 14B Image→Video",
            tagline="High-fidelity image animation · 480p · 24 GB+",
            family="wan",
            t2v=None,
            i2v=PipeRef(
                "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
                "WanImageToVideoPipeline",
                guidance=5.0,
                image_encoder_fp32=True,
            ),
            base_size=(832, 480),
            size_multiple=16,
            fps=16,
            default_frames=81,
            max_frames=81,
            frame_step=4,
            steps={"draft": 20, "standard": 30, "high": 40},
            min_vram_gb=24,
            full_vram_gb=64,
            negative_prompt=WAN_NEGATIVE,
            license="Apache-2.0",
            text_encoder_gb=11.5,
            homepage="https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
        ),
        ModelSpec(
            key="wan2.2-a14b",
            name="Wan 2.2 · A14B (max quality)",
            tagline="Highest realism · 720p · text & image · 40 GB+",
            family="wan",
            t2v=PipeRef(
                "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
                "WanPipeline",
                guidance=4.0,
                extra={"guidance_scale_2": 3.0},
            ),
            i2v=PipeRef("Wan-AI/Wan2.2-I2V-A14B-Diffusers", "WanImageToVideoPipeline", guidance=3.5),
            base_size=(1280, 720),
            size_multiple=16,
            fps=16,
            default_frames=81,
            max_frames=81,
            frame_step=4,
            steps={"draft": 20, "standard": 30, "high": 40},
            min_vram_gb=40,
            full_vram_gb=80,
            negative_prompt=WAN_NEGATIVE,
            license="Apache-2.0",
            text_encoder_gb=11.5,
            homepage="https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        ),
        ModelSpec(
            key="preview",
            name="Preview (no AI)",
            tagline="Test the app on any computer · camera moves on your image · no GPU",
            family="preview",
            t2v=PipeRef(None, "preview", guidance=0.0),
            i2v=PipeRef(None, "preview", guidance=0.0),
            base_size=(832, 480),
            size_multiple=16,
            fps=24,
            default_frames=121,
            max_frames=241,
            frame_step=1,
            steps={"draft": 8, "standard": 12, "high": 16},
            min_vram_gb=0,
            full_vram_gb=0,
            negative_prompt="",
            license="MIT",
            homepage="",
        ),
    ]
}

ASPECT_RATIOS: dict[str, float] = {
    "16:9": 16 / 9,
    "9:16": 9 / 16,
    "1:1": 1.0,
    "4:3": 4 / 3,
    "3:4": 3 / 4,
    "21:9": 21 / 9,
}


def get_model(key: str) -> ModelSpec:
    try:
        return MODELS[key]
    except KeyError:
        raise ValueError(f"Unknown model '{key}'. Choose one of: {', '.join(MODELS)}") from None


def auto_model(mode: str, vram_gb: float, has_gpu: bool) -> str:
    """Pick the best model that will realistically run on this machine."""
    if not has_gpu:
        return "preview"
    if vram_gb >= 20:
        return "wan2.2-5b"
    if mode == "t2v" and vram_gb >= 6:
        return "wan2.1-1.3b"
    return "ltx-video"


def resolve_size(spec: ModelSpec, aspect: float) -> tuple[int, int]:
    """Width/height near the model's native pixel budget for a given aspect."""
    bw, bh = spec.base_size
    base_aspect = bw / bh
    # Use the exact training resolution when the request matches it.
    if abs(aspect / base_aspect - 1) < 0.04:
        return bw, bh
    if abs(aspect * base_aspect - 1) < 0.04:
        return bh, bw
    area = bw * bh
    m = spec.size_multiple
    w = max(m, int(round(math.sqrt(area * aspect) / m)) * m)
    h = max(m, int(round(math.sqrt(area / aspect) / m)) * m)
    return w, h


def resolve_frames(spec: ModelSpec, seconds: float) -> int:
    """Number of frames for a duration, snapped to the model's frame grid."""
    step = spec.frame_step
    max_k = (spec.max_frames - 1) // step
    wanted = max(2, round(seconds * spec.fps))
    k = min(max_k, max(1, round((wanted - 1) / step)))
    return k * step + 1
