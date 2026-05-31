FROM python:3.11-slim

RUN apt-get update && apt-get install -y \
    libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1 \
    --no-install-recommends && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN mkdir -p /app/models /app/data

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY app ./app

ENV DATABASE_URL=sqlite:////app/data/defect_log.db
ENV MODEL_PATH=/app/models/best_int8.onnx
ENV MODEL_VERSION=yolov8m-int8-v1

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
