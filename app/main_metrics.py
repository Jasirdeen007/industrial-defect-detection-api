from prometheus_client import Counter, Gauge, Histogram


defects_detected_total = Counter(
    "defects_detected_total",
    "Detected defects by class and severity.",
    ["defect_class", "severity"],
)

inference_duration_seconds = Histogram(
    "inference_duration_seconds",
    "Defect detector inference duration in seconds.",
)

defect_rate_last_100 = Gauge(
    "defect_rate_last_100",
    "Defect rate percentage for the last 100 logged defective inspections.",
)
