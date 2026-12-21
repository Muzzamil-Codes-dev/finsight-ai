FROM node:22-bookworm-slim AS frontend
WORKDIR /build/web
COPY web/package*.json ./
RUN npm ci --include=dev --no-audit --no-fund
COPY web/ ./
COPY results/ /build/results/
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 finsight \
    && mkdir -p data/raw results \
    && chown finsight:finsight data/raw results
COPY requirements-web.txt ./
RUN python -m pip install -r requirements-web.txt
COPY src/ ./src/
COPY config/config.yaml ./config/
COPY data/documents/SAMPLE_10K_AAPL.txt ./data/documents/
COPY --from=frontend /build/web/dist/ ./web/dist/
COPY ["Start FinSight.command", "./"]
USER finsight
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10m \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/workspace', timeout=4).close()"
ENTRYPOINT ["/bin/bash", "Start FinSight.command", "--container"]
