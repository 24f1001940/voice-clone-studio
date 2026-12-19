FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONHASHSEED=42 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt
COPY backend /app/backend
EXPOSE 8000
CMD ["uvicorn", "backend.voice_studio.app:app", "--host", "0.0.0.0", "--port", "8000"]
