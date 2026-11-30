# Stage 3A: non-root runtime, system-wide package install before USER switch, and grpc entrypoint.
# Base image pinned on 2026-12-01 from the OCI index of python:3.11-slim
# (3.11.18-slim-trixie, index digest resolved via docker.m.daocloud.io because
# registry-1.docker.io is unreachable from this environment).
FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34
WORKDIR /app

# Build context is the repository root, not omnilss-server/: the image must
# install this checkout's GPL core, not a published omnilss==0.4.0 which does
# not exist on PyPI.  requirements.txt keeps its exact pins; the core pin is
# replaced by the local source tree at build time.
COPY omnilss/ ./omnilss/
COPY omnilss-server/requirements.txt ./
RUN sed '/^omnilss==/d' requirements.txt > /tmp/requirements.txt && \
    pip install --no-cache-dir -r /tmp/requirements.txt && \
    pip install --no-cache-dir ./omnilss

RUN useradd --create-home --uid 10001 appuser
COPY --chown=appuser:appuser omnilss-server/main.py omnilss-server/grpc_main.py ./
USER appuser

EXPOSE 8000 50051
HEALTHCHECK --interval=15s --timeout=5s --retries=3 \
  CMD python -c "import os, ssl, urllib.request; scheme='https' if os.getenv('OMNILSS_TLS_CERT') else 'http'; ctx=ssl._create_unverified_context() if scheme=='https' else None; urllib.request.urlopen(f'{scheme}://127.0.0.1:8000/health', timeout=3, context=ctx)"
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
