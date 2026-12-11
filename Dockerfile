# A named wheelhouse context can provide a local cache for restricted networks.
FROM scratch AS wheelhouse

FROM node:22-bookworm-slim AS frontend
WORKDIR /build
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/index.html web/vite.config.js ./
COPY web/public/ ./public/
COPY web/src/ ./src/
RUN npm run build

FROM python:3.13-slim-bookworm AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TORCH_HOME=/opt/torch OMP_NUM_THREADS=3
WORKDIR /app

COPY requirements.txt requirements-web.txt requirements-web-fraud.txt ./
ARG PIP_NO_INDEX=0
RUN --mount=type=bind,from=wheelhouse,target=/wheelhouse \
    --mount=type=cache,id=vericlaim-pip,target=/root/.cache/pip \
    python -m pip install --retries 8 --timeout 30 --find-links /wheelhouse \
        --index-url https://download.pytorch.org/whl/cpu \
        torch==2.15.0 torchvision==0.29.2 \
    && python -m pip install --retries 8 --timeout 30 --find-links /wheelhouse \
        -r requirements-web-fraud.txt waitress==3.0.2

# Cache the official frozen weights so a started container can score photos offline.
RUN --mount=type=bind,from=wheelhouse,target=/wheelhouse \
    if [ -f /wheelhouse/resnet18-f37072fd.pth ]; then \
        checkpoint=/opt/torch/hub/checkpoints/resnet18-f37072fd.pth; \
        install -D -m 644 /wheelhouse/resnet18-f37072fd.pth "$checkpoint"; \
        echo "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec  $checkpoint" | sha256sum -c -; \
    fi \
    && python -c "from torchvision.models import ResNet18_Weights; ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=False, check_hash=True)" \
    && mkdir -p /app/runs \
    && chown 10001:10001 /app/runs

COPY vericlaim/ ./vericlaim/
COPY training/ ./training/
COPY playgrounds/ ./playgrounds/
COPY tests/ ./tests/
COPY contracts/ ./contracts/
COPY data/sample-claim/ ./data/sample-claim/
COPY data/synthetic-dataset/ ./data/synthetic-dataset/
COPY models/damage.pt models/fraud.joblib models/fraud.json ./models/
COPY --from=frontend /build/dist/ ./web/dist/

USER 10001:10001
EXPOSE 8765
CMD ["python", "-m", "vericlaim.web", "--host", "0.0.0.0", "--wsgi", "--damage-model", "models/damage.pt", "--fraud-model", "models/fraud.joblib"]
