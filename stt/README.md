# AI Vision STT

GPU-backed Japanese speech-to-text service for AI Vision Agent. It wraps
`faster-whisper==1.2.1` with a small raw-audio HTTP API. The deployed profile
uses `large-v3-turbo`, beam search, and a speech-sensitive Silero VAD profile.

## API

- `GET /healthz`: process health
- `GET /readyz`: loaded model/device details
- `POST /transcribe?language=ja`: raw `audio/*` request body

The response contains the full transcript, detected language, inference time,
and timestamped segments. Requests are serialized inside the Pod to avoid
concurrent GPU overcommit. Audio is decoded in memory and is not persisted.

## Runtime defaults

```text
STT_MODEL=large-v3-turbo
STT_DEVICE=cuda
STT_COMPUTE_TYPE=float16
STT_MAX_AUDIO_BYTES=8000000
STT_BEAM_SIZE=3
STT_VAD_THRESHOLD=0.35
STT_VAD_MIN_SPEECH_MS=150
STT_VAD_MIN_SILENCE_MS=500
STT_VAD_SPEECH_PAD_MS=250
HF_HOME=/models
```

The k3s Deployment requests one RTX A5000 and mounts the
`ai-vision-stt-cache` PVC at `/models`. The first start downloads the model from
Hugging Face; later starts reuse the PVC.

Build from the repository root:

```bash
docker build --tag kimlab/ai-vision-stt:0.2.0 stt
```

Upstream implementation and model behavior are documented by
[faster-whisper](https://github.com/SYSTRAN/faster-whisper).
