# AI Vision Agent Runtime

Local camera observation and hands-free character conversation runtime.

## Implementation status

Runtime 0.5.0 is deployed on k3s with:

- browser camera capture, scene-change-triggered autonomous observation loop
- browser microphone capture, adaptive voice activity detection, 550ms speech
  chunking, server-side transcript accumulation, and automatic turn ending
- faster-whisper `large-v3-turbo` Japanese STT on a dedicated RTX A5000
- qwen3.5:0.8b for fixed backchannel selection and qwen3.5:9b for every full reply
- periodic silent visual Observation updates injected into the next conversation turn
- exact duplicate audio transcripts suppressed for four seconds
- bounded in-memory observation and dialogue history
- streamed 9B text, phrase/sentence-level VOICEVOX synthesis overlapped with generation,
  queued browser playback, and Web Audio lip sync
- duplex-preview barge-in: microphone monitoring continues during generation and
  playback, then aborts and replans from the new speech plus the already-heard prefix
- immersive uncertainty policy: ordinary uncertainty is expressed in-character
  instead of as repeated evidence or capability disclaimers
- Live2D action adapter and the separately managed Momose Hiyori sample on PVC
- health, readiness, status, and Prometheus-format metrics endpoints

The two runtime paths are:

```text
browser camera
  -> qwen3.5:9b visual Observation JSON
  -> cached latest visual context
  -> silent allowlisted Live2D action

browser microphone
  -> continuous browser VAD, including during assistant playback
  -> non-overlapping 16kHz WAV chunks -> faster-whisper
  -> accumulated transcript -> qwen3.5:0.8b fixed backchannel selection
  -> turn commit after about 1.3s total silence
  -> latest visual context + role-based dialogue history
  -> streamed qwen3.5:9b natural-language reply
  -> completed speakable phrase -> VOICEVOX while later text is generated
  -> ordered WAV playback + allowlisted Runtime Action + Live2D

barge-in while generating or speaking
  -> stop queued audio + abort active Ollama stream
  -> preserve interrupted user turn + approximate already-played assistant prefix
  -> append new STT fragments + latest visual context
  -> restart qwen3.5:9b without repeating unheard or already-heard text
```

Camera frames and microphone audio are processed in memory and are not written
to disk. Session text and generated WAV data use bounded in-memory caches and
are lost when the Pod restarts.

## Local mock run

Mock mode does not require Ollama, faster-whisper, or VOICEVOX. Text conversation
and camera-cycle contracts remain testable; microphone transcription requires
the STT service.

```bash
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
| `AI_VISION_OLLAMA_FAST_MODEL` | `qwen3.5:0.8b`; backchannel selector only |
| `AI_VISION_OLLAMA_NUM_CTX` | `8192` |
| `AI_VISION_STT_URL` | `http://faster-whisper:8000` |
| `AI_VISION_STT_ENABLED` | `true` |
| `AI_VISION_STT_TIMEOUT_SECONDS` | `60` |
| `AI_VISION_VOICEVOX_URL` | `http://voicevox:50021` |
| `AI_VISION_VOICEVOX_SPEAKER` | `3` |
| `AI_VISION_TTS_ENABLED` | `true` |
| `AI_VISION_ALWAYS_SPEAK` | `false`; make autonomous cycles speak for testing |
| `AI_VISION_DUPLICATE_AUDIO_WINDOW_SECONDS` | `4`; suppress repeated STT results |
| `AI_VISION_PREWARM_BACKCHANNELS` | `false`; k3s sets `true` to cache fixed acknowledgement WAVs |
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
| `POST /api/conversation/stream` | Stream 9B text and sentence audio as NDJSON |
| `POST /api/conversation/audio?session_id=...` | Transcribe one audio turn and respond |
| `POST /api/conversation/audio/chunk?session_id=...` | Transcribe and accumulate one speech fragment |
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

An interrupted continuation can additionally include:

```json
{
  "session_id": "browser-example",
  "text": "途中だけど補足するね",
  "interrupted_turn": {
    "user_text": "さっきの案を詳しく説明して",
    "assistant_spoken": "まず構成を二つに分けると"
  }
}
```

The server replaces a prematurely committed full answer with only the text that
the browser reports as already played, then regenerates against the latest
cached VLM observation. The field is bounded and treated as untrusted context.

Audio endpoints accept `audio/webm`, `audio/ogg`, `audio/wav`, `audio/mp4`, or
`audio/mpeg` as the raw request body. The browser captures PCM, downsamples it
to 16kHz mono, and sends non-overlapping 16-bit WAV chunks. A 550ms pause sends
a chunk to STT; a resumed utterance is appended to the same pending turn. The
turn is committed after about 1.3 seconds of total silence.

The streaming endpoint uses newline-delimited JSON events: `start`,
`text_delta`, zero or more ordered `audio` events, then `done`. Each completed
Japanese sentence, or a sufficiently long comma-delimited phrase, is submitted
to VOICEVOX on a worker while Ollama continues generating later text.

## TTS latency choice

VOICEVOX remains the active Japanese TTS because it provides the selected
character voices and a stable local HTTP API. Runtime 0.5.0 explicitly gives
the CPU engine four threads, pre-generates the finite set of backchannels, and
hides full-reply synthesis latency through phrase-level overlap. The official
VOICEVOX engine also has an NVIDIA image, but both RTX A5000 devices are already
assigned to Ollama and faster-whisper. Piper was evaluated as a lighter option,
but its official voice list still does not provide a maintained Japanese voice.
See the [VOICEVOX engine](https://github.com/VOICEVOX/voicevox_engine) and
[Piper voice list](https://github.com/rhasspy/piper/blob/master/VOICES.md).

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
PYTHONPATH=. python3 -m unittest discover -s tests -v
```

The current suite contains 34 contract, Runtime, and HTTP server tests. Runtime
0.5.0 retains the real-cluster checks established for chunked Japanese WAV
transcription, transcript accumulation, streamed 9B text, and ordered VOICEVOX
phrase output. Browser camera and microphone permission still require a
localhost or HTTPS origin.

The real-cluster chunk test transcribed two Japanese fragments in 236ms and
238ms, preserved their order in the pending turn, produced the first 9B token
at 0.96s, and made the first phrase WAV available at 1.92s. The cached commit
acknowledgement is emitted earlier, at roughly 0.56s on warm models.

## STT service

The dedicated faster-whisper service lives in [`stt/`](stt/). Build it with:

```bash
docker build --tag kimlab/ai-vision-stt:0.2.0 stt
```

## Current limitations

- STT is low-latency chunked transcription, not a token-streaming recognizer.
- This release is an interruptible cascade, not an audio-native full-duplex
  model. Barge-in relies on browser echo cancellation plus an output-aware VAD
  threshold; headphones give the most reliable test.
- VOICEVOX returns one complete WAV per speakable phrase. Audio samples themselves are
  not streamed from the synthesizer.
- VLM context is the latest cached silent Observation, not a fresh frame on
  every voice turn.
- State, history, metrics, and generated WAV data are lost after Pod restart.
- External tool execution and persistent memory remain disabled.

The native speech-model evaluation and GPU constraints are documented in
[FULL_DUPLEX.md](FULL_DUPLEX.md). The current first-choice Japanese experiment
is Apache-2.0 `LLM-jp-Moshi-v1`; it requires a dedicated 24 GB GPU and therefore
cannot run concurrently with the existing dedicated faster-whisper pod on this
two-GPU host without changing the resource profile.
