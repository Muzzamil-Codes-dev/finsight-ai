# FinSight AI — containerised Streamlit dashboard
#
# Build:  docker build -t finsight-ai .
# Run:    docker run -p 8501:8501 finsight-ai
#
# The image installs all dependencies and launches the dashboard. To populate
# data/models inside the container, either mount pre-built artifacts as a volume
# or run the pipeline steps (see README) before serving.

FROM python:3.11-slim

# System libs needed by LightGBM (libgomp) and general scientific wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Keep Python lean and predictable inside the container.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# Install dependencies first so this layer is cached across code changes.
# Use the CPU torch index to avoid pulling CUDA wheels into the image.
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Copy the project source.
COPY . .

# Streamlit serves here.
EXPOSE 8501
ENV STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Simple container healthcheck against Streamlit's health endpoint.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app/streamlit_app.py"]
