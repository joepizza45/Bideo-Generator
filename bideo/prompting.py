"""Prompt enhancement: turn a short idea into a detailed, realistic shot description.

Open video models respond far better to long, concrete prompts that spell out
subject, motion, setting, lighting and camera. Two enhancers are provided:

* ``smart`` — instant, deterministic, rule-based. Always available.
* ``ai``    — rewrites the prompt with a small local instruct LLM (default
  Qwen2.5-3B-Instruct). Free and offline after the first download; falls back
  to ``smart`` on any error.
"""

from __future__ import annotations

import gc
import logging
import os
import re
import threading

log = logging.getLogger("bideo.prompt")

STYLES: dict[str, dict[str, str]] = {
    "cinematic": {
        "label": "Cinematic",
        "text": "Cinematic shot on a 35mm lens with shallow depth of field, natural film grain, "
        "soft volumetric light and a rich but natural color grade.",
    },
    "documentary": {
        "label": "Documentary",
        "text": "Documentary footage with available natural light, true-to-life colors and a "
        "candid, unposed feel.",
    },
    "smartphone": {
        "label": "Smartphone",
        "text": "Authentic smartphone video with everyday lighting, slight auto-exposure shifts "
        "and a casual, real-life feel.",
    },
    "nature": {
        "label": "Nature film",
        "text": "Nature documentary cinematography with a long telephoto lens, golden-hour light "
        "and crisp detail in fur, feathers, leaves and water.",
    },
    "aerial": {
        "label": "Aerial",
        "text": "Aerial footage with a wide establishing view, high dynamic range, atmospheric "
        "haze in the distance and crisp detail.",
    },
    "product": {
        "label": "Commercial",
        "text": "High-end commercial shot with clean studio lighting, soft reflections, "
        "precise focus and premium color.",
    },
    "vintage": {
        "label": "Vintage film",
        "text": "Shot on 16mm film with warm faded colors, visible grain, gentle halation and "
        "slight gate weave.",
    },
    "none": {"label": "No style", "text": ""},
}

CAMERAS: dict[str, dict[str, str]] = {
    "auto": {"label": "Auto", "text": ""},
    "static": {"label": "Static", "text": "The camera is locked off on a tripod and stays perfectly still."},
    "push_in": {"label": "Push in", "text": "The camera slowly and smoothly pushes in toward the subject."},
    "pull_out": {"label": "Pull out", "text": "The camera slowly pulls back to reveal more of the surroundings."},
    "pan_left": {"label": "Pan left", "text": "The camera pans smoothly to the left."},
    "pan_right": {"label": "Pan right", "text": "The camera pans smoothly to the right."},
    "tilt_up": {"label": "Tilt up", "text": "The camera tilts slowly upward."},
    "orbit": {"label": "Orbit", "text": "The camera glides in a slow, smooth orbit around the subject."},
    "tracking": {"label": "Tracking", "text": "The camera tracks alongside the subject, keeping pace as it moves."},
    "handheld": {"label": "Handheld", "text": "Handheld camera with subtle, natural movement."},
    "drone": {"label": "Drone", "text": "A smooth aerial drone shot glides forward high above the scene."},
}

REALISM = (
    "Photorealistic, lifelike textures and materials, accurate lighting and shadows, "
    "realistic physics and fluid natural motion, sharp detail, high dynamic range, 4K."
)

I2V_DEFAULT = "The scene comes to life with natural, subtle motion while staying faithful to the original image."

_CAMERA_WORDS = re.compile(
    r"\b(camera|pans?|panning|tilts?|dolly|zoom(s|ing)?|tracking|orbit(s|ing)?|drone|aerial|handheld|close-up|wide shot)\b",
    re.I,
)


def _sentence(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip().strip('"').strip()
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    if text[-1] not in ".!?":
        text += "."
    return text


def smart_enhance(prompt: str, style: str = "cinematic", camera: str = "auto", mode: str = "t2v") -> str:
    """Expand a prompt with camera, style and realism cues (no model needed)."""
    base = _sentence(prompt)
    if not base and mode == "i2v":
        base = I2V_DEFAULT
    parts = [base]
    cam = CAMERAS.get(camera, CAMERAS["auto"])["text"]
    if cam:
        parts.append(cam)
    elif mode == "t2v" and not _CAMERA_WORDS.search(base):
        parts.append("Smooth, steady camera movement.")
    style_text = STYLES.get(style, STYLES["none"])["text"]
    if style_text:
        parts.append(style_text)
    # Long, already-detailed prompts get only a light realism nudge.
    if len(base.split()) > 90:
        parts.append("Photorealistic, natural motion.")
    else:
        parts.append(REALISM)
    return " ".join(p for p in parts if p)


_SYSTEM_PROMPT = """You write prompts for an AI video model that generates photorealistic footage.
Rewrite the user's idea as ONE vivid paragraph of 70-120 words in present tense. Describe, in this order:
the main subject and its appearance; the specific action and how it moves over the clip; the setting
and background; lighting, weather and time of day; the camera framing and movement; the visual style.
Rules: keep every detail the user gave and never change the subject. Add concrete, physically
plausible details that make it look like real camera footage. It is a single continuous shot with no
cuts. No lists, headings, quotes or commentary - output only the paragraph."""

_I2V_NOTE = """The video starts from a photo the user supplied, which you cannot see. Focus on MOTION:
how the subject, environment and camera move from that first frame. Keep the scene consistent with
the user's description and do not invent a different setting."""


class LLMEnhancer:
    """Rewrite prompts with a small local instruct model (loaded on demand)."""

    def __init__(self, model_id: str | None = None):
        self.model_id = model_id or os.environ.get("BIDEO_PROMPT_LLM", "Qwen/Qwen2.5-3B-Instruct")
        self._lock = threading.Lock()

    def enhance(self, prompt: str, style: str, camera: str, mode: str) -> str:
        with self._lock:
            return self._run(prompt, style, camera, mode)

    def _run(self, prompt: str, style: str, camera: str, mode: str) -> str:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "cpu"
        dtype = torch.bfloat16  # half the RAM of float32 and well supported on modern CPUs
        if torch.cuda.is_available():
            free, _ = torch.cuda.mem_get_info()
            if free / 1024**3 > 8:
                device = "cuda"
                dtype = torch.float16
        tok = AutoTokenizer.from_pretrained(self.model_id)
        from .engine import transformers_dtype

        model = AutoModelForCausalLM.from_pretrained(self.model_id, **transformers_dtype(dtype)).to(device)
        try:
            hints = []
            cam = CAMERAS.get(camera, CAMERAS["auto"])["text"]
            if cam:
                hints.append(f"Camera: {cam}")
            style_text = STYLES.get(style, STYLES["none"])["text"]
            if style_text:
                hints.append(f"Style: {style_text}")
            user = f"Idea: {prompt.strip() or I2V_DEFAULT}"
            if hints:
                user += "\n" + "\n".join(hints)
            system = _SYSTEM_PROMPT + ("\n" + _I2V_NOTE if mode == "i2v" else "")
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tok([text], return_tensors="pt").to(device)
            with torch.inference_mode():
                out = model.generate(
                    **inputs,
                    max_new_tokens=260,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=tok.eos_token_id,
                )
            result = tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return _clean_llm_output(result)


def _clean_llm_output(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^(here('s| is)[^:\n]*:|prompt:|rewritten prompt:)\s*", "", text, flags=re.I)
    text = text.strip().strip('"').strip()
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    text = re.sub(r"\s+", " ", paragraphs[0] if paragraphs else "").strip()
    if len(text.split()) < 12:
        raise ValueError("LLM returned an unusably short prompt")
    return text[:2000]


_llm: LLMEnhancer | None = None


def enhance(prompt: str, style: str, camera: str, mode: str, method: str) -> tuple[str, str]:
    """Return ``(final_prompt, method_used)``."""
    global _llm
    if method == "off":
        text = _sentence(prompt) or (I2V_DEFAULT if mode == "i2v" else "")
        return text, "off"
    if method == "ai":
        try:
            if _llm is None:
                _llm = LLMEnhancer()
            text = _llm.enhance(prompt, style, camera, mode)
            # Make sure the realism cue survives the rewrite.
            if "photorealistic" not in text.lower():
                text = f"{text} Photorealistic, natural motion."
            return text, "ai"
        except Exception as exc:  # noqa: BLE001 - any failure falls back to smart
            log.warning("AI prompt enhancer unavailable (%s); using smart enhancer", exc)
    return smart_enhance(prompt, style, camera, mode), "smart"
