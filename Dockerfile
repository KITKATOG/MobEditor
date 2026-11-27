# Reelcraft: remote MCP video editor
FROM python:3.11-slim

# FFmpeg (with libass for captions) and fonts that stand in for Arial on Linux
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg fonts-liberation fonts-dejavu-core fontconfig \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN uv sync --frozen --no-dev --extra transcribe --extra faces --extra analysis

ENV REELCRAFT_HOST=0.0.0.0 \
    REELCRAFT_DATA_DIR=/data \
    REELCRAFT_WHISPER_MODEL=base \
    PATH="/app/.venv/bin:$PATH"
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health')" || exit 1
CMD ["reelcraft"]
