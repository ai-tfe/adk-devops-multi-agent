FROM python:3.11-slim

RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin appuser
WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=appuser:appuser . /app
USER 10001:10001

ENV PORT=8080 \
    PYTHONUNBUFFERED=1 \
    ADK_MODEL=openai/test/qwen2.5-0.5b \
    FOUNDRY_MODEL=test/qwen2.5-0.5b \
    GCP_GEAP_ENGINE_ID=2869061243472183296

CMD ["uvicorn", "app.fast_api_app:app", "--host", "0.0.0.0", "--port", "8080"]
