# PlantCare AI backend (FastAPI + CPU-only PyTorch).
#   docker build -t plantcare-api .
#   docker run -p 8000:8000 -e PLANTCARE_CORS_ORIGINS=https://your-site.vercel.app plantcare-api
# Needs artifacts/model.pth in the build context (train it, or download the released file).
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PLANTCARE_NUM_THREADS=2

WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend/ backend/
COPY artifacts/model.pth artifacts/model.pth

# Run as an unprivileged user (uid 1000 also matches Hugging Face Spaces).
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
# Hosts such as Render and Railway set $PORT; default to 8000 elsewhere.
CMD ["sh", "-c", "exec uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
