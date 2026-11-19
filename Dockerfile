# Ironvane: application image.
#   docker build -t ironvane .                      # runtime image
#   docker build --target test -t ironvane-test .   # builds AND runs the full test suite inside the image
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# ---- test stage: not part of the runtime image ------------------------------------------------
FROM base AS test
COPY requirements-dev.txt .
RUN pip install -r requirements-dev.txt
COPY app.py run.py validate_cmapss.py ./
COPY fleetpm ./fleetpm
COPY static ./static
COPY schemas ./schemas
COPY tests ./tests
COPY scripts ./scripts
COPY Dockerfile docker-compose.yml .dockerignore ./
COPY deploy ./deploy
COPY vercel ./vercel
RUN python -m pytest tests -q --no-header -p no:cacheprovider

# ---- runtime image ------------------------------------------------------------------------------
FROM base AS runtime
COPY app.py ./
COPY fleetpm ./fleetpm
COPY static ./static
COPY schemas ./schemas
# Unprivileged user; /data is the only writable place (database, generated keys, backups).
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin fleet \
 && mkdir -p /data /import && chown fleet:fleet /data
USER 10001
ENV FLEET_DATA_DIR=/data \
    FLEET_HOST=0.0.0.0 \
    FLEET_PORT=8765
VOLUME ["/data"]
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8765/api/health', timeout=4).status == 200 else 1)"]
CMD ["python", "app.py"]
