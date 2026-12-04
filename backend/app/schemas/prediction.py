"""Response models for the public API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ClassScore(BaseModel):
    class_name: str = Field(description="Raw model label, e.g. 'Tomato_Early_blight'")
    plant: str
    condition: str
    is_healthy: bool
    confidence: float = Field(ge=0, le=1, description="Softmax probability; not a calibrated certainty")


class ClassLabel(BaseModel):
    class_name: str
    plant: str
    condition: str
    is_healthy: bool


class Source(BaseModel):
    title: str
    url: str


class DiseaseInfo(BaseModel):
    description: str
    symptoms: list[str]
    prevention: list[str]
    sources: list[Source]


class PredictionResponse(BaseModel):
    success: Literal[True] = True
    prediction: ClassScore
    alternatives: list[ClassScore]
    warning: str | None
    inference_time_ms: float
    model_id: str
    disease_info: DiseaseInfo | None


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    model_ready: bool
    architecture: str | None
    model_id: str | None
    num_classes: int | None
    image_size: int | None
    class_names: list[str]
    classes: list[ClassLabel] = Field(description="Readable label for every class, in the requested language")
    supported_formats: list[str]
    max_upload_mb: float
    low_confidence_threshold: float


class ErrorResponse(BaseModel):
    success: Literal[False] = False
    detail: str
