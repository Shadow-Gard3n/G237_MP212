import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model.joblib"))

MODEL_FEATURES = [
    "loom_age_yr",
    "thread_count",
    "power_cuts_min",
    "weaver_exp_yr",
    "humidity_pct",
    "shift_hours",
    "month",
    "day_of_week",
    "fabric",
    "shed",
]

EXTRA_LOG_KEYS = ("event", "request_id", "inputs", "prediction", "latency_ms")
IST = timezone(timedelta(hours=5, minutes=30))


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in EXTRA_LOG_KEYS:
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class StdoutHandler(logging.StreamHandler):
    def __init__(self):
        super().__init__()

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, value):
        pass


def get_logger(name: str = "mp212-api") -> logging.Logger:
    logger = logging.getLogger(name)
    if not any(getattr(h, "is_mp212_handler", False) for h in logger.handlers):
        handler = StdoutHandler()
        handler.setFormatter(JsonFormatter())
        handler.is_mp212_handler = True
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


log = get_logger()


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    loom_age_yr: float = Field(..., ge=0)
    thread_count: float = Field(..., gt=0)
    power_cuts_min: float = Field(..., ge=0, le=250)
    weaver_exp_yr: float = Field(..., ge=0)
    humidity_pct: float = Field(..., ge=0, le=100)
    shift_hours: float = Field(..., gt=0, le=24)
    fabric: Literal["cotton", "silk", "polyester"]
    shed: Literal["Shed 1", "Shed 2", "Shed 3"]

    @field_validator("fabric", mode="before")
    @classmethod
    def normalise_fabric(cls, value):
        return value.strip().lower() if isinstance(value, str) else value


class PredictResponse(BaseModel):
    prediction: float
    unit: str = "metres_per_shift"


def today_ist() -> datetime:
    return datetime.now(IST)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    if MODEL_PATH.exists():
        app.state.model = joblib.load(MODEL_PATH)
        log.info("model loaded", extra={"event": "model_loaded"})
    else:
        log.warning("model file not found", extra={"event": "model_missing"})
    yield


app = FastAPI(title="MP212 Power Loom Output API", version="1.0", lifespan=lifespan)
app.state.model = None


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": app.state.model is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    model = app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    inputs = req.model_dump()
    now = today_ist()
    row = pd.DataFrame(
        [{**inputs, "month": now.month, "day_of_week": now.weekday()}],
        columns=MODEL_FEATURES,
    )
    start = time.perf_counter()
    prediction = float(model.predict(row)[0])
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    log.info(
        "prediction made",
        extra={
            "event": "prediction",
            "request_id": str(uuid.uuid4()),
            "inputs": inputs,
            "prediction": round(prediction, 3),
            "latency_ms": latency_ms,
        },
    )
    return PredictResponse(prediction=round(prediction, 3))
