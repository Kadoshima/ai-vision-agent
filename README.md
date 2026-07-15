# AI Vision Agent Runtime

Local camera observation and hands-free character conversation runtime.

## Implementation status

Runtime 0.3.3 is deployed on k3s with:

- browser camera capture, scene-change-triggered autonomous observation loop
- browser microphone capture, voice activity detection, automatic turn ending,
  adaptive noise threshold, and half-duplex echo suppression
- faster-whisper `large-v3-turbo` Japanese STT on a dedicated RTX A5000
- qwen3.5:2b for short conversation and qwen3.5:9b for visual/complex turns
- periodic silent visual Observation updates injected into the next conversation turn
- exact duplicate audio transcripts suppressed for four seconds
- bounded in-memory observation and dialogue history
- VOICEVOX synthesis, browser audio playback, and Web Audio lip sync
- Live2D action adapter and the separately managed Momose Hiyori sample on PVC
- health, readiness, status, and Prometheus-format metrics endpoints

The two runtime paths are:

```text
browser camera
  -> qwen3.5:9b visual Observation JSON
  -> cached latest visual context
  -> silent allowlisted Live2D action

browser microphone
  -> browser VAD -> complete 16kHz WAV -> faster-whisper transcript
  -> latest visual context + role-based dialogue history
  -> qwen3.5:2b or qwen3.5:9b natural-language reply
  -> allowlisted Runtime Action -> VOICEVOX WAV + Live2D
```

Camera frames and microphone audio are processed in memory and are not written
to disk. Session text and generated WAV data use bounded in-memory caches and
are lost when the Pod restarts.

## Local mock run

Mock mode does not require Ollama, faster-whisper, or VOICEVOX. Text conversation
and camera-cycle contracts remain testable; microphone transcription requires
the STT service.

```bash
cd services/ai-vision-agent
AI_VISION_MOCK_MODE=true AI_VISION_TTS_ENABLED=false \
AI_VISION_STT_ENABLED=false \
  python3 -m ai_vision_agent.server --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080`. Browser camera and microphone APIs work on
localhost. A LAN URL using plain HTTP is not a secure browser context.

## Configuration

| Variable | Default |
|---|---|
| `AI_VISION_OLLAMA_URL` | `http://ollama.ollama.svc.cluster.local:11434` |
| `AI_VISION_OLLAMA_MODEL` | `qwen3.5:9b` |
| `AI_VISION_OLLAMA_FAST_MODEL` | `qwen3.5:2b` |
| `AI_VISION_OLLAMA_NUM_CTX` | `8192` |
| `AI_VISION_STT_URL` | `http://faster-whisper:8000` |
| `AI_VISION_STT_ENABLED` | `true` |
| `AI_VISION_STT_TIMEOUT_SECONDS` | `60` |
| `AI_VISION_VOICEVOX_URL` | `http://voicevox:50021` |
| `AI_VISION_VOICEVOX_SPEAKER` | `3` |
| `AI_VISION_TTS_ENABLED` | `true` |
| `AI_VISION_ALWAYS_SPEAK` | `false`; make autonomous cycles speak for testing |
| `AI_VISION_DUPLICATE_AUDIO_WINDOW_SECONDS` | `4`; suppress repeated STT results |
| `AI_VISION_MOCK_MODE` | `false` |
| `AI_VISION_PERSONA` | Built-in short Japanese laboratory persona |
| `AI_VISION_LIVE2D_DIR` | `/live2d` |

## HTTP endpoints

| Endpoint | Purpose |
|---|---|
| `GET /healthz` | Process liveness |
| `GET /readyz` | Both Ollama models, STT, and VOICEVOX readiness |
| `GET /api/status` | UI-readable upstream status |
| `GET /api/config` | Public browser configuration |
| `POST /api/cycle` | Refresh the cached visual context and silent Live2D action |
| `POST /api/conversation` | Run one text conversation turn |
| `POST /api/conversation/audio?session_id=...` | Transcribe one audio turn and respond |
| `POST /api/session/reset` | Clear one session's observation/dialogue history |
| `GET /api/audio/<trace>.wav` | Read a bounded cached synthesis result |
| `GET /metrics` | Prometheus text metrics |

Text conversation request:

```json
{
  "session_id": "browser-example",
  "text": "今カメラには何が見えてる？"
}
```

Audio conversation accepts `audio/webm`, `audio/ogg`, `audio/wav`, `audio/mp4`,
or `audio/mpeg` as the raw request body. The browser captures PCM, downsamples it
to 16kHz mono, and sends a complete 16-bit WAV for consistent decoding.

## Live2D assets

Live2D Cubism Core and model files are not committed or built into the image.
Their licenses and model-specific terms are handled by the operator. The current
PVC contains the official Momose Hiyori PRO runtime and:

```text
bootstrap.js
pixi.min.js
unsafe-eval.min.js
live2dcubismcore.min.js
cubism4.min.js
model/hiyori_pro_t11.model3.json
model/hiyori_pro_t11.moc3
model/hiyori_pro_t11.2048/*.png
model/motion/*.motion3.json
```

`live2d/hiyori.bootstrap.example.js` maps Hiyori's motion groups to the Agent
allowlist. The sample has no expression files, so emotion is expressed through
motion, gaze, speech, and UI state. Hiyori's individual condition prohibits
design changes. The UI displays the required long-form attribution. Review the
[official sample page](https://www.live2d.com/learn/sample/momose-hiyori/) and
[sample terms](https://www.live2d.com/learn/sample/model-terms/) before use or
distribution.

## Tests

```bash
PYTHONPATH=services/ai-vision-agent \
  python3 -m unittest discover -s services/ai-vision-agent/tests -v
```

The current suite contains 26 contract, Runtime, and HTTP server tests. Runtime
0.3.3 has also passed real-cluster checks for both model routes, Japanese WAV
transcription, VOICEVOX output, and a headless browser check covering Hiyori,
microphone permission, text conversation, and audio playback.

## Current limitations

- Conversation is turn-based HTTP; response text and audio are not streamed.
- Microphone input is intentionally paused during recognition and assistant
  playback to prevent the speaker output from being transcribed as a new turn.
  Barge-in is disabled until an echo-reference-aware audio path is implemented.
- VOICEVOX synthesizes a whole reply before playback. It is currently the main
  latency bottleneck; sentence-level audio queues are the next optimization.
- VLM context is the latest cached silent Observation, not a fresh frame on
  every voice turn.
- State, history, metrics, and generated WAV data are lost after Pod restart.
- External tool execution and persistent memory remain disabled.
