FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install --yes --no-install-recommends python3 python3-pip python3-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir -r /app/requirements.txt

COPY server.py /app/server.py
RUN useradd --create-home --uid 10002 stt \
    && mkdir -p /models \
    && chown -R stt:stt /app /models

USER stt
ENV PATH=/opt/venv/bin:$PATH
ENV HF_HOME=/models
ENV STT_HOST=0.0.0.0
ENV STT_PORT=8000

EXPOSE 8000
CMD ["python3", "/app/server.py"]
