FROM python:3.12-slim

WORKDIR /app

COPY ai_vision_agent /app/ai_vision_agent
COPY static /app/static
COPY schemas /app/schemas

ENV PYTHONPATH=/app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV AI_VISION_HOST=0.0.0.0
ENV AI_VISION_PORT=8080
ENV AI_VISION_STATIC_DIR=/app/static
ENV AI_VISION_LIVE2D_DIR=/live2d

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /live2d \
    && chown -R appuser:appuser /app /live2d

USER appuser

EXPOSE 8080

CMD ["python3", "-m", "ai_vision_agent.server"]
