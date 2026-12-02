"""Reading and writing video files with the ffmpeg binary bundled by imageio-ffmpeg."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
from PIL import Image


def to_uint8_frames(frames: Any) -> np.ndarray:
    """Normalize pipeline output (PIL list / float array / uint8 array) to uint8 (F, H, W, 3)."""
    if isinstance(frames, list) and frames and isinstance(frames[0], Image.Image):
        return np.stack([np.asarray(f.convert("RGB")) for f in frames])
    if hasattr(frames, "detach"):  # torch tensor
        frames = frames.detach().float().cpu().numpy()
    arr = np.asarray(frames)
    if arr.ndim == 5:
        arr = arr[0]
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D video frames, got shape {arr.shape}")
    if arr.shape[-1] not in (1, 3, 4) and arr.shape[1] in (1, 3, 4):
        arr = np.moveaxis(arr, 1, -1)  # (F, C, H, W) -> (F, H, W, C)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if np.isnan(arr).any():
            raise RuntimeError(
                "The model produced NaN (blank) frames. This usually means the GPU does not "
                "support bfloat16; try BIDEO_DTYPE=float32 or a smaller model."
            )
        arr = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]
    return np.ascontiguousarray(arr)


def write_video(frames: np.ndarray, path: Path, fps: float, crf: int = 17) -> None:
    """Encode uint8 frames (F, H, W, 3) to an H.264 MP4 that plays everywhere."""
    frames = to_uint8_frames(frames)
    f, h, w, _ = frames.shape
    if w % 2 or h % 2:  # yuv420p needs even dimensions
        frames = frames[:, : h - h % 2, : w - w % 2]
        h, w = frames.shape[1:3]
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (w, h),
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        quality=None,
        macro_block_size=1,
        output_params=["-crf", str(crf), "-preset", "medium", "-movflags", "+faststart"],
    )
    writer.send(None)
    for frame in frames:
        writer.send(np.ascontiguousarray(frame))
    writer.close()


def read_video(path: Path) -> tuple[np.ndarray, float]:
    """Decode an MP4 into uint8 frames (F, H, W, 3) and its frame rate."""
    gen = imageio_ffmpeg.read_frames(str(path))
    meta = next(gen)
    w, h = meta["size"]
    frames = [np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3) for buf in gen]
    if not frames:
        raise ValueError(f"No frames in {path}")
    return np.stack(frames), float(meta.get("fps") or 24)


def last_frame(path: Path) -> Image.Image:
    frames, _ = read_video(path)
    return Image.fromarray(frames[-1])


def save_poster(frames: np.ndarray, path: Path, max_side: int = 640) -> None:
    """Save a JPEG poster frame for the gallery."""
    frame = frames[min(len(frames) - 1, len(frames) // 3)]
    img = Image.fromarray(frame)
    img.thumbnail((max_side, max_side), Image.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "JPEG", quality=88)


def resample_fps(frames: np.ndarray, src_fps: float, dst_fps: float) -> np.ndarray:
    """Nearest-frame resample so a clip keeps its real-time duration at a new fps."""
    if abs(src_fps - dst_fps) < 1e-3:
        return frames
    duration = len(frames) / src_fps
    n = max(1, round(duration * dst_fps))
    idx = np.clip(np.round(np.arange(n) * src_fps / dst_fps).astype(int), 0, len(frames) - 1)
    return frames[idx]


def smooth_motion(src: Path, dst: Path, target_fps: int) -> None:
    """Motion-compensated frame interpolation (e.g. 16 fps -> 32 fps) via ffmpeg."""
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-vf",
        f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=1800)


def fit_image(image: Image.Image, width: int, height: int) -> Image.Image:
    """Center-crop an image to the target aspect ratio, then resize to exactly (width, height)."""
    image = image.convert("RGB")
    src_w, src_h = image.size
    target = width / height
    if src_w / src_h > target:
        new_w = round(src_h * target)
        left = (src_w - new_w) // 2
        image = image.crop((left, 0, left + new_w, src_h))
    else:
        new_h = round(src_w / target)
        top = (src_h - new_h) // 2
        image = image.crop((0, top, src_w, top + new_h))
    return image.resize((width, height), Image.LANCZOS)
