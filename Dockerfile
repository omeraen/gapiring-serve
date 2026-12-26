FROM python:3.11-slim-bookworm AS gapiring-builder

WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends patch

ADD --checksum=sha256:f56c5372cc9d250c7193362baa2eb610765d0164e380b3dc9f0ff68fd599b4f7 \
    https://files.pythonhosted.org/packages/source/g/gapiring/gapiring-0.2.1.tar.gz ./
RUN tar -xzf gapiring-0.2.1.tar.gz
COPY patches/gapiring-0.2.1.patch .
RUN patch --batch --fuzz=0 -d gapiring-0.2.1 -p1 < gapiring-0.2.1.patch \
    && python -m pip wheel --no-deps --wheel-dir=/dist ./gapiring-0.2.1

FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt .
COPY --from=gapiring-builder /dist/ ./dist/
RUN python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip check

ENV HF_HOME=/var/cache/huggingface
RUN install -d -o 10001 -g 10001 "$HF_HOME"
COPY app/ app/

USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-graceful-shutdown", "5"]
