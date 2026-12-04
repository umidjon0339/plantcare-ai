"""HTTP endpoints."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile, status

from backend.app.disease_info import Language, describe, disease_info
from backend.app.ml.predict import LOW_CONFIDENCE_THRESHOLD, ClassScore, Predictor
from backend.app.ml.preprocessing import InvalidImageError, load_image
from backend.app.schemas.prediction import (
    ErrorResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB: generous for phone photos, bounded for RAM.
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
SUPPORTED_FORMATS = ["JPEG", "PNG", "WebP"]

router = APIRouter()


def _predictor(request: Request) -> Predictor | None:
    return request.app.state.predictor


LANG_QUERY = Query("en", description="Language for plant, condition and disease text: 'en' or 'uz'")


def _score(score: ClassScore, lang: Language) -> dict:
    return {"class_name": score.class_name, "confidence": score.confidence, **describe(score.class_name, lang)}


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    return HealthResponse(model_loaded=_predictor(request) is not None)


@router.get("/model-info", response_model=ModelInfoResponse)
def model_info(request: Request, lang: Language = LANG_QUERY) -> ModelInfoResponse:
    predictor = _predictor(request)
    return ModelInfoResponse(
        model_ready=predictor is not None,
        architecture=predictor.architecture if predictor else None,
        model_id=predictor.model_id if predictor else None,
        num_classes=predictor.num_classes if predictor else None,
        image_size=predictor.image_size if predictor else None,
        class_names=predictor.class_names if predictor else [],
        classes=[{"class_name": c, **describe(c, lang)} for c in predictor.class_names] if predictor else [],
        supported_formats=SUPPORTED_FORMATS,
        max_upload_mb=MAX_UPLOAD_BYTES / (1024 * 1024),
        low_confidence_threshold=LOW_CONFIDENCE_THRESHOLD,
    )


@router.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        status.HTTP_413_CONTENT_TOO_LARGE: {"model": ErrorResponse},
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {"model": ErrorResponse},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
)
def predict(request: Request, file: UploadFile = File(...), lang: Language = LANG_QUERY) -> PredictionResponse:
    # A sync endpoint: FastAPI runs it in a worker thread, so model inference
    # never blocks the event loop.
    predictor = _predictor(request)
    if predictor is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "The model is not ready. Train a model and place it at artifacts/model.pth, then restart the API.",
        )
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Unsupported file type '{file.content_type}'. Upload a JPEG, PNG or WebP image.",
        )

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    try:
        image = load_image(data)
    except InvalidImageError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

    result = predictor.predict(image)
    return PredictionResponse(
        prediction=_score(result.prediction, lang),
        alternatives=[_score(s, lang) for s in result.alternatives],
        warning=result.warning,
        inference_time_ms=result.inference_time_ms,
        model_id=result.model_id,
        disease_info=disease_info(result.prediction.class_name, lang),
    )
