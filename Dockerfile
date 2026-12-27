FROM python:3.12-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements-core.txt .
RUN pip install --no-cache-dir -r requirements-core.txt

FROM base AS test

COPY requirements-dev.txt .
RUN pip install --no-cache-dir -r requirements-dev.txt

ENV PYTHONPATH=/app

COPY . .

CMD ["pytest", "-v"]

FROM base AS dashboard-deps

COPY requirements-dashboard.txt .
RUN pip install --no-cache-dir -r requirements-dashboard.txt

FROM dashboard-deps AS dashboard

ENV PYTHONPATH=/app

COPY . .

CMD ["streamlit", "run", "src/dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]

FROM dashboard-deps AS pipeline

COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.3,<2.7" && \
    pip install --no-cache-dir -r requirements.txt

ENV PYTHONPATH=/app

COPY . .

RUN mkdir -p \
    /app/data/bronze/subreddits \
    /app/data/bronze/posts \
    /app/data/bronze/comments \
    /app/data/silver/comments_clean \
    /app/data/silver/comments_scored \
    /app/data/silver/quarantine \
    /app/data/gold \
    /app/data/state/checkpoints \
    /app/data/interchange \
    /app/data/logs

CMD ["python", "main.py"]
