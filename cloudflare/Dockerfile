FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    CW_DEFER_CATALOG=1 \
    PORT=8080

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      fonts-dejavu-core \
      libglib2.0-0 \
      libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv

WORKDIR /app

# Copy only the CreativeWorkshop runtime + manifests + cloudflare server
COPY assembly ./assembly
COPY bin ./bin
COPY modules ./modules
COPY runtimes ./runtimes
COPY interfaces ./interfaces
COPY spec ./spec
COPY providers ./providers
COPY cloudflare/__init__.py ./cloudflare/__init__.py
COPY cloudflare/requirements.txt ./cloudflare/requirements.txt
COPY cloudflare/darkroom.py ./cloudflare/darkroom.py
COPY cloudflare/server.py ./cloudflare/server.py

# Prepare CreativeWorkshop base venv and pre-install lightweight image providers:
# - opencv: image.adjust.brighten-faces (YuNet + CIELAB) and composites
# - pillow: 48 everyday photo adjust/filter/geometry utilities
# - rembg:  offline AI background removal & subject segmentation (U2-Net-P)
RUN chmod +x ./bin/cw ./bin/cw-mcp && \
    export UV_CACHE_DIR=/app/.cw/cache/uv && \
    uv venv --python 3.12 /app/.venv && \
    uv pip install --python /app/.venv/bin/python -r /app/assembly/requirements.txt && \
    ./bin/cw add opencv && \
    ./bin/cw add pillow && \
    ./bin/cw add rembg && \
    uv venv --python 3.12 /app/.cf-venv && \
    uv pip install --python /app/.cf-venv/bin/python -r /app/cloudflare/requirements.txt && \
    rm -rf /app/.cw/cache/uv /root/.cache

EXPOSE 8080

CMD ["/app/.cf-venv/bin/uvicorn", "cloudflare.server:app", "--host", "0.0.0.0", "--port", "8080"]
