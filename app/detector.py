from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image


CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled_in_scale",
    "scratches",
]

SEVERITY_COLORS = {
    "CRITICAL": (0, 0, 255),
    "HIGH": (0, 69, 255),
    "MEDIUM": (0, 165, 255),
    "LOW": (0, 255, 255),
}


class DefectDetector:
    def __init__(
        self,
        model_path: str | os.PathLike[str] | None = None,
        conf_threshold: float = 0.40,
        iou_threshold: float = 0.45,
        input_size: int = 640,
    ) -> None:
        self.model_path = Path(model_path or os.getenv("MODEL_PATH", "./models/best_int8.onnx"))
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, image_bytes: bytes) -> tuple[np.ndarray, tuple[int, int]]:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        original_size = image.size
        resized = image.resize((self.input_size, self.input_size))
        array = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = np.transpose(array, (2, 0, 1))[None, ...]
        return tensor.astype(np.float32), original_size

    def predict(self, image_bytes: bytes) -> list[dict[str, Any]]:
        tensor, original_size = self.preprocess(image_bytes)
        outputs = self.session.run(None, {self.input_name: tensor})
        return self._postprocess(outputs[0], original_size)

    def draw_boxes(self, image_bytes: bytes, detections: list[dict[str, Any]]) -> bytes:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        frame = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

        if not detections:
            cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (0, 255, 0), 3)
        else:
            for detection in detections:
                x1, y1, x2, y2 = detection["bbox"]
                severity = detection.get("severity", "LOW")
                color = SEVERITY_COLORS.get(severity, (0, 255, 255))
                label = f"{detection['defect_class']} {detection['confidence']:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(y1 - 8, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        ok, encoded = cv2.imencode(".jpg", frame)
        if not ok:
            raise RuntimeError("Failed to encode annotated image")
        return encoded.tobytes()

    def _postprocess(self, output: np.ndarray, original_size: tuple[int, int]) -> list[dict[str, Any]]:
        predictions = np.squeeze(output)
        if predictions.ndim != 2:
            return []

        if predictions.shape[0] < predictions.shape[1]:
            predictions = predictions.T

        original_width, original_height = original_size
        x_scale = original_width / self.input_size
        y_scale = original_height / self.input_size
        boxes: list[list[int]] = []
        scores: list[float] = []
        class_ids: list[int] = []

        for row in predictions:
            if row.shape[0] < 5:
                continue

            class_scores = row[4:]
            class_id = int(np.argmax(class_scores))
            confidence = float(class_scores[class_id])
            if confidence < self.conf_threshold:
                continue

            x_center, y_center, width, height = row[:4]
            x1 = int(max(0, (x_center - width / 2) * x_scale))
            y1 = int(max(0, (y_center - height / 2) * y_scale))
            x2 = int(min(original_width, (x_center + width / 2) * x_scale))
            y2 = int(min(original_height, (y_center + height / 2) * y_scale))
            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(confidence)
            class_ids.append(class_id)

        selected = cv2.dnn.NMSBoxes(boxes, scores, self.conf_threshold, self.iou_threshold)
        if len(selected) == 0:
            return []

        detections: list[dict[str, Any]] = []
        for index in np.array(selected).flatten():
            x, y, width, height = boxes[int(index)]
            class_id = class_ids[int(index)]
            detections.append(
                {
                    "defect_class": CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else str(class_id),
                    "confidence": round(scores[int(index)], 4),
                    "bbox": [x, y, x + width, y + height],
                }
            )

        return sorted(detections, key=lambda item: item["confidence"], reverse=True)
