# Route C: the commercial tier ships as its own process and reaches Core only
# over gRPC.  NOTE: pin the base image digest in release builds; no registry
# access is available in this environment, so no digest is guessed here.
FROM python:3.11-slim
WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .

RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8001
CMD ["uvicorn", "omnilss_pro.service:app", "--host", "0.0.0.0", "--port", "8001"]
