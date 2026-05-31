from __future__ import annotations

import os
import time
from datetime import datetime, time as datetime_time

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import Response
from sqlalchemy import func
from sqlalchemy.orm import Session

from .database import get_db
from .main_metrics import defect_rate_last_100, defects_detected_total, inference_duration_seconds
from .models import DefectLog
from .schemas import DetectResponse, StatsResponse, ViolationItem
from .severity import compute_recommendation, compute_severity


router = APIRouter()


def get_detector(request: Request):
    detector = getattr(request.app.state, "detector", None)
    if detector is None:
        raise HTTPException(status_code=503, detail="Detector is not loaded")
    return detector


@router.post("/detect", response_model=DetectResponse)
async def detect(
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> DetectResponse:
    detector = get_detector(request)
    image_bytes = await file.read()
    product_id = f"PRD-{datetime.utcnow().strftime('%Y%m%d-%H%M%S-%f')}"

    start = time.perf_counter()
    detections = detector.predict(image_bytes)
    inference_time_ms = (time.perf_counter() - start) * 1000

    enriched = []
    for detection in detections:
        severity = compute_severity(float(detection["confidence"]))
        enriched_detection = {**detection, "severity": severity}
        enriched.append(enriched_detection)
        defects_detected_total.labels(defect_class=detection["defect_class"], severity=severity).inc()

    recommendation = compute_recommendation(enriched)
    for detection in enriched:
        db.add(
            DefectLog(
                product_id=product_id,
                defect_class=detection["defect_class"],
                confidence=float(detection["confidence"]),
                severity=detection["severity"],
                recommendation=recommendation,
                inference_time_ms=inference_time_ms,
            )
        )
    db.commit()

    inference_duration_seconds.observe(inference_time_ms / 1000)
    update_defect_rate_gauge(db)

    return DetectResponse(
        product_id=product_id,
        inference_time_ms=round(inference_time_ms, 2),
        defects_found=bool(enriched),
        defects=enriched,
        recommendation=recommendation,
        model_version=os.getenv("MODEL_VERSION", "yolov8m-int8-v1"),
    )


@router.post("/annotated-image")
async def annotated_image(request: Request, file: UploadFile = File(...)) -> Response:
    detector = get_detector(request)
    image_bytes = await file.read()
    detections = detector.predict(image_bytes)
    enriched = [{**item, "severity": compute_severity(float(item["confidence"]))} for item in detections]
    return Response(content=detector.draw_boxes(image_bytes, enriched), media_type="image/jpeg")


@router.get("/violations", response_model=list[ViolationItem])
def violations(date: str | None = None, limit: int = 50, db: Session = Depends(get_db)):
    query = db.query(DefectLog).order_by(DefectLog.timestamp.desc())
    if date:
        try:
            selected_date = datetime.strptime(date, "%Y-%m-%d").date()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="date must use YYYY-MM-DD") from exc
        start = datetime.combine(selected_date, datetime_time.min)
        end = datetime.combine(selected_date, datetime_time.max)
        query = query.filter(DefectLog.timestamp >= start, DefectLog.timestamp <= end)
    return query.limit(min(max(limit, 1), 500)).all()


@router.get("/stats", response_model=StatsResponse)
def stats(db: Session = Depends(get_db)) -> StatsResponse:
    total_defects = db.query(DefectLog).count()
    total_inspections = db.query(DefectLog.product_id).distinct().count()
    avg_inference = db.query(func.avg(DefectLog.inference_time_ms)).scalar() or 0.0
    top_row = (
        db.query(DefectLog.defect_class, func.count(DefectLog.id).label("count"))
        .group_by(DefectLog.defect_class)
        .order_by(func.count(DefectLog.id).desc())
        .first()
    )
    defect_rate = 100.0 if total_inspections and total_defects else 0.0
    return StatsResponse(
        total_inspections=total_inspections,
        total_defects=total_defects,
        defect_rate_percent=round(defect_rate, 2),
        top_defect_class=top_row[0] if top_row else None,
        avg_inference_ms=round(float(avg_inference), 2),
    )


@router.get("/health")
def health(request: Request, db: Session = Depends(get_db)):
    db.query(func.count(DefectLog.id)).scalar()
    model_loaded = getattr(request.app.state, "detector", None) is not None
    return {
        "status": "ok" if model_loaded else "degraded",
        "model": os.getenv("MODEL_VERSION", "yolov8m-int8-v1"),
        "db": "connected",
    }


def update_defect_rate_gauge(db: Session) -> None:
    recent_product_ids = [
        row[0]
        for row in db.query(DefectLog.product_id)
        .order_by(DefectLog.timestamp.desc())
        .limit(100)
        .all()
    ]
    if not recent_product_ids:
        defect_rate_last_100.set(0)
        return
    defect_rate_last_100.set(100.0)
