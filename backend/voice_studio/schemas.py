from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .config import MAX_TEXT_CHARS


class SpeechRequest(BaseModel):
    voice_id: str = Field(min_length=8, max_length=64)
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    speed: float = Field(default=1.0, ge=0.7, le=1.3)

    @field_validator("text")
    @classmethod
    def nonblank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text cannot be blank")
        return value.strip()


class StoryLine(BaseModel):
    kind: Literal["dialogue", "narration", "pause"] = "dialogue"
    voice_id: str | None = None
    text: str = Field(default="", max_length=MAX_TEXT_CHARS)
    pause_ms: int = Field(default=0, ge=0, le=10000)
    emotion: str | None = Field(default=None, max_length=40)

    @field_validator("text")
    @classmethod
    def normalized_text(cls, value: str) -> str:
        return value.strip()


class StoryRequest(BaseModel):
    title: str = Field(default="Untitled story", min_length=1, max_length=120)
    lines: list[StoryLine] = Field(min_length=1, max_length=40)
    speed: float = Field(default=1.0, ge=0.7, le=1.3)

    @model_validator(mode="after")
    def bound_total_text(self):
        if sum(len(line.text) for line in self.lines) > 20000:
            raise ValueError("A story can contain up to 20,000 characters total")
        return self


class VideoRequest(BaseModel):
    audio_artifact_id: str = Field(min_length=8, max_length=64)
