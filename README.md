# AI Vision Agent Runtime

Camera-to-character MVP runtime for the AI Vision autonomous agent.

## Implementation Status

Implemented and locally verified:

- browser camera capture and scene-change-triggered loop
- separate Ollama observation and decision calls with strict JSON schemas
- bounded in-memory session history, repetition suppression, and WAV cache
- VOICEVOX synthesis with visual-only degradation when TTS is unavailable
- optional always-speak test mode with an Observation-summary fallback
- Live2D action adapter and Web Audio lip sync
- health, readiness, status, and Prometheus-format metrics endpoints

The checked-in fallback avatar works without external assets. Runtime 0.1.4 is
deployed on k3s and has completed a real qwen3.5:9b multimodal
observation/decision cycle and
a VOICEVOX synthesis check. The deployment also renders the official Mark-kun
sample model from the separately managed Live2D PVC. See the
[k3s runbook](../../k3s/apps/ai-vision-agent/README.md) for deployment status
and access URLs.

The service hosts a browser UI and runs one complete cycle:

```text
browser camera
  -> Ollama visual observation JSON
  -> Ollama action JSON
  -> VOICEVOX WAV
  -> Live2D adapter and browser audio
```

Images are processed in memory and are not written to disk. The runtime keeps
only a bounded text history per browser session and a bounded in-memory WAV
cache.

## Local Mock Run

Mock mode does not require Ollama or VOICEVOX.

```bash
cd services/ai-vision-agent
AI_VISION_MOCK_MODE=true AI_VISION_TTS_ENABLED=false \
  python3 -m ai_vision_agent.server --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080`. Browser camera access works on localhost. A LAN
URL using plain HTTP is not a secure browser context; use HTTPS for remote
access.

## Local Real Run

Prepare the model in Ollama and start VOICEVOX, then run:

```bash
ollama pull qwen3.5:9b

AI_VISION_OLLAMA_URL=http://127.0.0.1:11434 \
AI_VISION_VOICEVOX_URL=http://127.0.0.1:50021 \
python3 -m ai_vision_agent.server --host 127.0.0.1 --port 8080
```

Important environment variables:

| Variable | Default |
|---|---|
| `AI_VISION_OLLAMA_URL` | `http://ollama.ollama.svc.cluster.local:11434` |
| `AI_VISION_OLLAMA_MODEL` | `qwen3.5:9b` |
| `AI_VISION_OLLAMA_NUM_CTX` | `8192` |
| `AI_VISION_VOICEVOX_URL` | `http://voicevox:50021` |
| `AI_VISION_VOICEVOX_SPEAKER` | `3` |
| `AI_VISION_TTS_ENABLED` | `true` |
| `AI_VISION_ALWAYS_SPEAK` | `false`; make every successful cycle speak for testing |
| `AI_VISION_MOCK_MODE` | `false` |
| `AI_VISION_PERSONA` | Built-in short Japanese laboratory persona |
| `AI_VISION_LIVE2D_DIR` | `/live2d` |

## HTTP Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /healthz` | Process liveness |
| `GET /readyz` | Ollama model and VOICEVOX readiness |
| `GET /api/status` | UI-readable upstream status |
| `GET /api/config` | Public browser configuration |
| `POST /api/cycle` | Run observation, decision, and TTS |
| `POST /api/session/reset` | Clear one session's text history |
| `GET /api/audio/<trace>.wav` | Read a bounded cached synthesis result |
| `GET /metrics` | Prometheus text metrics |

Cycle request:

```json
{
  "session_id": "browser-example",
  "mime_type": "image/jpeg",
  "image_base64": "/9j/..."
}
```

## Live2D Assets

Live2D Cubism Core and model files are not committed or built into the image.
Their licenses and model-specific terms must be handled by the operator.

The browser always loads `/live2d/bootstrap.js`. Populate the mounted Live2D
directory with:

```text
bootstrap.js
pixi.min.js
unsafe-eval.min.js
live2dcubismcore.min.js
cubism4.min.js
model/
  model3.json
  ... model textures, motions, and expressions
```

`live2d/bootstrap.example.js` shows the generic bridge registration. The
deployed Mark-kun integration uses `live2d/mark.bootstrap.example.js`,
PixiJS 6.5.10, @pixi/unsafe-eval 6.5.10 for a strict CSP, and
pixi-live2d-display 0.4.0. It expects
`model/mark_free_t04.model3.json`, maps the included motion groups to the Agent
action allowlist, and does not request expression files because this sample
contains none. Copy the selected template to `bootstrap.js` on the PVC.

The Mark-kun UI displays the attribution required by the Live2D original
character sample terms. Keep the character's cartoon identity and re-check the
current material agreement, sample-specific terms, and Cubism SDK license before
redistribution or a change of use. Without runtime assets the UI remains fully
usable with a clearly marked fallback avatar.

## Tests

From the repository root:

```bash
PYTHONPATH=services/ai-vision-agent python3 -m unittest discover -s services/ai-vision-agent/tests -v
```

The current suite contains 16 contract, Runtime, and HTTP server tests. The
container image `kimlab/ai-vision-agent:0.1.4` has also passed a mock-mode smoke
test for `/healthz` and `/api/cycle`.

## Current Limitations

- State, history, metrics, and generated WAV data are lost when the Pod restarts.
- The MVP handles one HTTP request per observation; it does not use WebSocket.
- STT, barge-in, external tool execution, and persistent memory are not enabled.
- Live2D SDK and model assets remain operator-managed under `/live2d`; they are
  intentionally excluded from Git and the Runtime image.
- Long-running soak tests and real-model latency measurements remain pending.
