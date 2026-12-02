"""Request schema shared by the web API and the CLI."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .models import ASPECT_RATIOS, MODELS
from .prompting import CAMERAS, STYLES


class GenerateParams(BaseModel):
    model_config = ConfigDict(extra="ignore")

    prompt: str = Field("", max_length=4000)
    negative_prompt: str | None = Field(None, max_length=2000)
    model: str = "auto"
    aspect_ratio: str = "16:9"
    duration: float = Field(5.0, ge=1.0, le=30.0)
    quality: Literal["draft", "standard", "high"] = "standard"
    style: str = "cinematic"
    camera: str = "auto"
    enhance: Literal["off", "smart", "ai"] = "smart"
    seed: int | None = Field(None, ge=-1, le=2**32 - 1)
    guidance: float | None = Field(None, ge=0, le=20)
    steps: int | None = Field(None, ge=1, le=150)
    smooth: bool = False
    count: int = Field(1, ge=1, le=4)
    extend_from: str | None = Field(None, pattern=r"^[a-f0-9]{12}$")

    @field_validator("model")
    @classmethod
    def _model(cls, v: str) -> str:
        if v != "auto" and v not in MODELS:
            raise ValueError(f"unknown model '{v}'")
        return v

    @field_validator("aspect_ratio")
    @classmethod
    def _aspect(cls, v: str) -> str:
        if v != "auto" and v not in ASPECT_RATIOS:
            raise ValueError(f"aspect ratio must be 'auto' or one of {', '.join(ASPECT_RATIOS)}")
        return v

    @field_validator("style")
    @classmethod
    def _style(cls, v: str) -> str:
        if v not in STYLES:
            raise ValueError(f"style must be one of {', '.join(STYLES)}")
        return v

    @field_validator("camera")
    @classmethod
    def _camera(cls, v: str) -> str:
        if v not in CAMERAS:
            raise ValueError(f"camera must be one of {', '.join(CAMERAS)}")
        return v
