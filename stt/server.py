"""Small HTTP wrapper around faster-whisper for browser conversation audio."""

from __future__ import annotations

import io
import json
import os
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from faster_whisper import WhisperModel


HOST = os.environ.get("STT_HOST", "0.0.0.0")
PORT = int(os.environ.get("STT_PORT", "8000"))
MODEL_NAME = os.environ.get("STT_MODEL", "small")
DEVICE = os.environ.get("STT_DEVICE", "cuda")
COMPUTE_TYPE = os.environ.get("STT_COMPUTE_TYPE", "float16")
MAX_AUDIO_BYTES = int(os.environ.get("STT_MAX_AUDIO_BYTES", "8000000"))
BEAM_SIZE = int(os.environ.get("STT_BEAM_SIZE", "3"))
VAD_THRESHOLD = float(os.environ.get("STT_VAD_THRESHOLD", "0.35"))
VAD_MIN_SPEECH_MS = int(os.environ.get("STT_VAD_MIN_SPEECH_MS", "150"))
VAD_MIN_SILENCE_MS = int(os.environ.get("STT_VAD_MIN_SILENCE_MS", "500"))
VAD_SPEECH_PAD_MS = int(os.environ.get("STT_VAD_SPEECH_PAD_MS", "250"))


class Runtime:
    def __init__(self) -> None:
        self.started_at = time.monotonic()
        self.lock = threading.Lock()
        self.model = WhisperModel(MODEL_NAME, device=DEVICE, compute_type=COMPUTE_TYPE)

    def transcribe(self, audio: bytes, language: str) -> dict[str, object]:
        started = time.monotonic()
        with self.lock:
            segments, info = self.model.transcribe(
                io.BytesIO(audio),
                language=language or "ja",
                beam_size=BEAM_SIZE,
                best_of=BEAM_SIZE,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=True,
                vad_parameters={
                    "threshold": VAD_THRESHOLD,
                    "min_speech_duration_ms": VAD_MIN_SPEECH_MS,
                    "min_silence_duration_ms": VAD_MIN_SILENCE_MS,
                    "speech_pad_ms": VAD_SPEECH_PAD_MS,
                },
                word_timestamps=False,
            )
            materialized = list(segments)
        text = " ".join(segment.text.strip() for segment in materialized if segment.text.strip()).strip()
        return {
            "text": text,
            "language": info.language,
            "language_probability": round(float(info.language_probability), 4),
            "duration_seconds": round(float(info.duration), 3),
            "inference_ms": round((time.monotonic() - started) * 1_000),
            "segments": [
                {
                    "start": round(float(segment.start), 3),
                    "end": round(float(segment.end), 3),
                    "text": segment.text.strip(),
                }
                for segment in materialized
            ],
        }


runtime = Runtime()


class Handler(BaseHTTPRequestHandler):
    server_version = "AIVisionSTT/0.1"

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/healthz":
            self._json(HTTPStatus.OK, {"ok": True, "service": "faster-whisper"})
            return
        if path == "/readyz":
            self._json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "service": "faster-whisper",
                    "model": MODEL_NAME,
                    "device": DEVICE,
                    "compute_type": COMPUTE_TYPE,
                    "beam_size": BEAM_SIZE,
                    "vad_threshold": VAD_THRESHOLD,
                },
            )
            return
        self._json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/transcribe":
            self._json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_AUDIO_BYTES:
                raise ValueError("audio payload is empty or exceeds size limit")
            content_type = self.headers.get("Content-Type", "").split(";", 1)[0]
            if not content_type.startswith("audio/"):
                raise ValueError("Content-Type must be audio/*")
            audio = self.rfile.read(length)
            language = parse_qs(parsed.query).get("language", ["ja"])[0]
            self._json(HTTPStatus.OK, runtime.transcribe(audio, language))
        except ValueError as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)})
        except Exception as exc:  # defensive boundary around PyAV/CUDA
            self._json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "transcription_failed", "detail": str(exc)},
            )

    def _json(self, status: HTTPStatus, payload: object) -> None:
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[ai-vision-stt] {self.address_string()} {fmt % args}", flush=True)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.daemon_threads = True
    print(
        f"ai-vision-stt listening on {HOST}:{PORT} model={MODEL_NAME} "
        f"device={DEVICE} compute_type={COMPUTE_TYPE} beam_size={BEAM_SIZE}",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
