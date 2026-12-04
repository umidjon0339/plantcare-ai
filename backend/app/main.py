"""FastAPI application.

Run from the project root:
    uvicorn backend.app.main:app --reload

Environment variables:
    PLANTCARE_MODEL_PATH    checkpoint to serve (default: artifacts/model.pth)
    PLANTCARE_NUM_THREADS   PyTorch CPU threads for inference (default: 2)
    PLANTCARE_CORS_ORIGINS  comma-separated allowed origins (default: local Next.js dev server)
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from backend.app.api.routes import router
from backend.app.ml.predict import Predictor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "artifacts" / "model.pth"
# Measured on an Intel Core Ultra 7 155U (results/comparison.md): the selected
# MobileNetV3 took 12.6 ms at 2 threads vs 12.2 ms at 8, so extra threads add
# almost nothing while taking cores away from the web server.
DEFAULT_NUM_THREADS = 2
DEFAULT_CORS_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"

logger = logging.getLogger("plantcare")


def load_predictor(model_path: Path) -> Predictor | None:
    """Load the model, or return None (model-not-ready state) if it is unavailable."""
    try:
        predictor = Predictor(model_path)
    except FileNotFoundError:
        logger.warning("No model at %s: /predict will return 503 until one is trained.", model_path)
        return None
    except (ValueError, KeyError, RuntimeError) as exc:  # Malformed or mismatched checkpoint.
        logger.error("Could not load model from %s: %s", model_path, exc)
        return None
    logger.info("Loaded %s (%d classes) from %s", predictor.model_id, predictor.num_classes, model_path)
    return predictor


def create_app(model_path: Path | None = None) -> FastAPI:
    model_path = model_path or Path(os.environ.get("PLANTCARE_MODEL_PATH", DEFAULT_MODEL_PATH))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        torch.set_num_threads(int(os.environ.get("PLANTCARE_NUM_THREADS", DEFAULT_NUM_THREADS)))
        app.state.predictor = load_predictor(model_path)  # Loaded once, reused by every request.
        yield

    app = FastAPI(
        title="PlantCare AI",
        description="Plant leaf disease classification. Educational use only; not an agricultural diagnosis.",
        version="1.0.0",
        lifespan=lifespan,
    )
    origins = [o.strip() for o in os.environ.get("PLANTCARE_CORS_ORIGINS", DEFAULT_CORS_ORIGINS).split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse({"success": False, "detail": exc.detail}, status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        missing_file = any(tuple(err.get("loc", ()))[-1:] == ("file",) for err in exc.errors())
        detail = "No file uploaded. Send the image as multipart form field 'file'." if missing_file else "Invalid request."
        return JSONResponse({"success": False, "detail": detail}, status_code=422)

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        # Log the full traceback server-side, but never leak internals to clients.
        logger.exception("Unhandled error", exc_info=exc)
        return JSONResponse({"success": False, "detail": "Internal server error."}, status_code=500)

    app.include_router(router)
    return app


app = create_app()
