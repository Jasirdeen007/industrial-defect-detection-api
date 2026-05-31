from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class DetectionItem(BaseModel):
    defect_class: str
    confidence: float
    bbox: list[int] = Field(description="[x1, y1, x2, y2]")
    severity: str


class DetectResponse(BaseModel):
    product_id: str
    inference_time_ms: float
    defects_found: bool
    defects: list[DetectionItem]
    recommendation: str
    model_version: str


class ViolationItem(BaseModel):
    id: int
    product_id: str
    timestamp: datetime
    defect_class: str
    confidence: float
    severity: str
    recommendation: str
    inference_time_ms: float

    model_config = {"from_attributes": True}


class StatsResponse(BaseModel):
    total_inspections: int
    total_defects: int
    defect_rate_percent: float
    top_defect_class: str | None
    avg_inference_ms: float
