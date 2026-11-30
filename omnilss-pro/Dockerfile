# Route C: the commercial tier ships as its own process and reaches Core only
# over gRPC.  Base image pinned on 2026-12-01 from the OCI index of
# python:3.11-slim (3.11.18-slim-trixie, resolved via docker.m.daocloud.io
# because registry-1.docker.io is unreachable from this environment).
FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34
WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .

RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8001
CMD ["uvicorn", "omnilss_pro.service:app", "--host", "0.0.0.0", "--port", "8001"]
