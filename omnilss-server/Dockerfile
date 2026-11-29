# Stage 3A: non-root runtime, system-wide package install before USER switch, and grpc entrypoint.
# NOTE: pin the base image digest in release CI builds:
#   FROM python:3.11-slim@sha256:<digest>
FROM python:3.11-slim
WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --uid 10001 appuser
COPY --chown=appuser:appuser main.py grpc_main.py ./
USER appuser

EXPOSE 8000 50051
HEALTHCHECK --interval=15s --timeout=5s --retries=3 \
  CMD python -c "import os, ssl, urllib.request; scheme='https' if os.getenv('OMNILSS_TLS_CERT') else 'http'; ctx=ssl._create_unverified_context() if scheme=='https' else None; urllib.request.urlopen(f'{scheme}://127.0.0.1:8000/health', timeout=3, context=ctx)"
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
