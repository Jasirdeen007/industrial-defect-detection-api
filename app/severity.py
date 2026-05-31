from __future__ import annotations


def compute_severity(confidence: float) -> str:
    if confidence >= 0.90:
        return "CRITICAL"
    if confidence >= 0.70:
        return "HIGH"
    if confidence >= 0.50:
        return "MEDIUM"
    return "LOW"


def compute_recommendation(detections: list[dict]) -> str:
    if not detections:
        return "PASS"

    severities = [item.get("severity") for item in detections]
    if "CRITICAL" in severities:
        return "REJECT"
    if severities.count("HIGH") >= 2:
        return "REJECT"
    return "REVIEW"
