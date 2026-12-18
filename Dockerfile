FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/app \
    MODEL_CACHE_DIR=/model-cache \
    FASTEMBED_CACHE_PATH=/model-cache/fastembed \
    HF_HOME=/model-cache/huggingface \
    FLASHRANK_CACHE_DIR=/model-cache/flashrank

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --requirement requirements.txt

RUN mkdir -p /home/app /model-cache/fastembed /model-cache/huggingface /model-cache/flashrank \
    && chown -R 10001:10001 /home/app /model-cache
COPY *.py ./
USER 10001:10001

CMD ["python", "docker_startup.py"]
