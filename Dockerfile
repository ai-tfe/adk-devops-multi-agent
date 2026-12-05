FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY . /app

ENV PORT=80 \
    PYTHONUNBUFFERED=1 \
    OPENAI_API_KEY=azure-foundry-runtime \
    ADK_MODEL=openai/test/qwen2.5-0.5b \
    FOUNDRY_MODEL=test/qwen2.5-0.5b \
    GCP_GEAP_ENGINE_ID=2869061243472183296

EXPOSE 80 8080
CMD ["uvicorn", "app.fast_api_app:app", "--host", "0.0.0.0", "--port", "80"]
