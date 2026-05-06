FROM node:22-slim AS frontend-build

WORKDIR /workspace/frontend

COPY frontend/package*.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim AS runtime-system

ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PIP_NO_CACHE_DIR=1
ENV PIP_NO_COMPILE=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ffmpeg \
    git \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.app.txt /workspace/requirements.app.txt

FROM runtime-system AS runtime-base

RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir --no-compile torch torchaudio --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir --no-compile -r /workspace/requirements.app.txt \
    && find /usr/local/lib/python3.11 -type d -name __pycache__ -prune -exec rm -rf {} +

COPY . /workspace
COPY --from=frontend-build /workspace/frontend/dist /workspace/frontend/dist

CMD ["python", "scripts/xtts_web.py"]

FROM runtime-system AS runtime-gpu

RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir --no-compile torch torchaudio --index-url https://download.pytorch.org/whl/cu126 \
    && python -m pip install --no-cache-dir --no-compile -r /workspace/requirements.app.txt \
    && find /usr/local/lib/python3.11 -type d -name __pycache__ -prune -exec rm -rf {} +

COPY . /workspace
COPY --from=frontend-build /workspace/frontend/dist /workspace/frontend/dist

CMD ["python", "scripts/xtts_web.py"]
