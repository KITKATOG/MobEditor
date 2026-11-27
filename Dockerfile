# MobEditor: an MCP server that edits phone videos from a chat
FROM python:3.11-slim

# FFmpeg (with libass for captions) and fonts that stand in for Arial on Linux
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg fonts-liberation fonts-dejavu-core fontconfig \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

# run as an unprivileged user (uid 1000, which Hugging Face Spaces also uses)
RUN useradd -m -u 1000 app && mkdir -p /data && chown app:app /data
WORKDIR /app
COPY --chown=app:app pyproject.toml uv.lock README.md LICENSE ./
COPY --chown=app:app src ./src
USER app
RUN uv sync --frozen --no-dev --extra transcribe --extra faces --extra analysis

ENV MOBEDITOR_HOST=0.0.0.0 \
    MOBEDITOR_PORT=8000 \
    MOBEDITOR_DATA_DIR=/data \
    MOBEDITOR_WHISPER_MODEL=base \
    HF_HOME=/data/.models \
    XDG_CACHE_HOME=/data/.cache \
    PATH="/app/.venv/bin:$PATH"
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1
CMD ["mobeditor"]
