FROM python:3.13-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

COPY requirements-inference.txt .
RUN pip install --no-cache-dir -r requirements-inference.txt
COPY run.py .
COPY src/archive_model.py src/archive_specialist.py src/archive_robust.py ./src/
COPY analysis/archive_model.joblib ./analysis/archive_model.joblib

CMD ["sh", "-c", "exec python /app/run.py --input-path \"$INPUT_PATH\" --output-path \"$OUTPUT_PATH\""]
