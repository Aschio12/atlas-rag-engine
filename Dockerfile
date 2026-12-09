FROM python:3.12-slim
WORKDIR /srv
RUN useradd --create-home --uid 1000 atlas \
 && mkdir -p /data/blobs && chown -R atlas /data
COPY pyproject.toml ./
COPY app ./app
RUN pip install --no-cache-dir .
# Optional OCR for scanned PDFs: docker build --build-arg WITH_OCR=true .
ARG WITH_OCR=false
RUN if [ "$WITH_OCR" = "true" ]; then \
      apt-get update \
      && apt-get install -y --no-install-recommends tesseract-ocr \
      && rm -rf /var/lib/apt/lists/* \
      && pip install --no-cache-dir ".[ocr]"; \
    fi
# Optional tracing exporter: docker build --build-arg WITH_OTEL=true .
ARG WITH_OTEL=false
RUN if [ "$WITH_OTEL" = "true" ]; then pip install --no-cache-dir ".[otel]"; fi
# Schema migrations, and the sample corpus and golden set for `atlas demo seed`
COPY alembic.ini ./
COPY migrations ./migrations
COPY benchmarks ./benchmarks
COPY scripts/entrypoint.sh /usr/local/bin/atlas-entrypoint
ENV STORAGE_DIR=/data/blobs
VOLUME /data
USER atlas
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=10 \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8000/health')"]
ENTRYPOINT ["atlas-entrypoint"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
