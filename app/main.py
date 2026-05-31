from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from .database import init_db
from .detector import DefectDetector


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    app.state.detector = DefectDetector(os.getenv("MODEL_PATH", "./models/best_int8.onnx"))
    yield


app = FastAPI(title="Defect Vision API", version="1.0.0", lifespan=lifespan)

from .routes import router  # noqa: E402

app.include_router(router)
Instrumentator().instrument(app).expose(app, endpoint="/metrics")
