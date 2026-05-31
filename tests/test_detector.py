from app.severity import compute_recommendation, compute_severity


def test_compute_severity_thresholds():
    assert compute_severity(0.95) == "CRITICAL"
    assert compute_severity(0.75) == "HIGH"
    assert compute_severity(0.55) == "MEDIUM"
    assert compute_severity(0.30) == "LOW"


def test_compute_recommendation():
    assert compute_recommendation([]) == "PASS"
    assert compute_recommendation([{"severity": "CRITICAL"}]) == "REJECT"
    assert compute_recommendation([{"severity": "HIGH"}, {"severity": "HIGH"}]) == "REJECT"
    assert compute_recommendation([{"severity": "MEDIUM"}]) == "REVIEW"
