# ChurnIQ API + dashboard image
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

# Pre-create dirs used at runtime
RUN mkdir -p data/raw data/processed artifacts/models reports mlruns

EXPOSE 8000 8501

# Default: API. Override command for dashboard: streamlit run dashboard/app.py
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
