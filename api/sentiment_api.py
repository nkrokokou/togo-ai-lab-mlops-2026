"""Serve the verified text-only sentiment pipeline and persist its predictions."""

import hashlib
import logging
import os
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

import joblib
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, StringConstraints

from http_metrics import HttpMetrics, HttpMetricsMiddleware
from prediction_journal import initialize_journal, record_prediction


DEFAULT_MODEL = (
    Path(__file__).resolve().parent.parent / "baseline-311" / "sentiment.joblib"
)
DEFAULT_DB = "predictions.sqlite3"
LOGGER = logging.getLogger(__name__)
Sentiment = Literal["negatif", "neutre", "positif"]
OpinionID = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]


@asynccontextmanager
async def lifespan(app: FastAPI):
    artifact = Path(os.environ.get("SENTIMENT_MODEL_PATH", DEFAULT_MODEL))
    if not artifact.is_file():
        raise RuntimeError(
            f"Sentiment artifact not found at {artifact}. "
            "Train the model or set SENTIMENT_MODEL_PATH."
        )

    # Use artifacts produced by the training step and kept in trusted storage.
    app.state.pipeline = joblib.load(artifact)
    app.state.model_version = hashlib.sha256(artifact.read_bytes()).hexdigest()
    app.state.journal_path = Path(os.environ.get("SENTIMENT_DB_PATH", DEFAULT_DB))
    initialize_journal(app.state.journal_path)
    app.state.http_metrics = HttpMetrics()
    yield


class PredictionInput(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    id_avis: OpinionID | None = None


class Prediction(BaseModel):
    id_avis: str
    prediction_id: int
    label: Sentiment
    model_version: str


app = FastAPI(title="Citizen feedback sentiment", lifespan=lifespan)
app.add_middleware(HttpMetricsMiddleware)


@app.get("/metrics", include_in_schema=False)
def metrics(request: Request):
    registry = request.app.state.http_metrics.registry
    return Response(generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST})


@app.get("/health")
def health():
    return {"status": "ready"}


@app.get("/model-info")
def model_info(request: Request):
    return {
        "model_type": "tfidf-logistic-regression",
        "model_version": request.app.state.model_version,
        "labels": request.app.state.pipeline.classes_.tolist(),
    }


@app.post("/predict", response_model=Prediction)
def predict(payload: PredictionInput, request: Request):
    state = request.app.state
    id_avis = payload.id_avis or uuid4().hex
    label = str(state.pipeline.predict([payload.text])[0])
    try:
        prediction_id = record_prediction(
            state.journal_path,
            id_avis=id_avis,
            label=label,
            model_version=state.model_version,
            text_length=len(payload.text),
        )
    except sqlite3.Error as error:
        LOGGER.exception("Could not persist prediction")
        raise HTTPException(status_code=503, detail="Prediction journal unavailable") from error

    return Prediction(
        id_avis=id_avis,
        prediction_id=prediction_id,
        label=label,
        model_version=state.model_version,
    )
