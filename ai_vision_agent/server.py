"""HTTP entrypoint for the AI Vision runtime and browser UI."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .clients import UpstreamError
from .contracts import ContractError
from .runtime import AgentRuntime, RequestError, Settings


_AUDIO_PATH = re.compile(r"^/api/audio/([a-f0-9]{32})\.wav$")


def make_handler(
    runtime: AgentRuntime,
    *,
    static_dir: Path,
    live2d_dir: Path | None,
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "AIVisionAgent/0.1"
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/healthz":
                self._send_json(HTTPStatus.OK, {"status": "ok", "service": "ai-vision-agent"})
                return
            if path == "/readyz":
                status = runtime.status()
                self._send_json(HTTPStatus.OK if status.get("ok") else HTTPStatus.SERVICE_UNAVAILABLE, status)
                return
            if path == "/api/config":
                self._send_json(HTTPStatus.OK, runtime.public_config())
                return
            if path == "/api/status":
                status = runtime.status()
                self._send_json(HTTPStatus.OK if status.get("ok") else HTTPStatus.SERVICE_UNAVAILABLE, status)
                return
            if path == "/metrics":
                self._send_bytes(
                    HTTPStatus.OK,
                    runtime.metrics.render().encode("utf-8"),
                    "text/plain; version=0.0.4; charset=utf-8",
                )
                return
            audio_match = _AUDIO_PATH.fullmatch(path)
            if audio_match:
                audio = runtime.audio.get(audio_match.group(1))
                if audio is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "audio_not_found"})
                else:
                    self._send_bytes(HTTPStatus.OK, audio, "audio/wav", cache_control="no-store")
                return
            if path.startswith("/live2d/"):
                self._serve_live2d(path)
                return
            static_name = {"/": "index.html", "/index.html": "index.html"}.get(path, path.lstrip("/"))
            if static_name in {"index.html", "app.js", "styles.css", "live2d-adapter.js"}:
                self._serve_file(static_dir / static_name, cache_control="no-cache")
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            try:
                if parsed.path == "/api/cycle":
                    payload = self._read_json()
                    self._send_json(HTTPStatus.OK, runtime.cycle(payload))
                    return
                if parsed.path == "/api/conversation":
                    payload = self._read_json()
                    self._send_json(HTTPStatus.OK, runtime.conversation(payload))
                    return
                if parsed.path == "/api/conversation/stream":
                    payload = self._read_json()
                    self._send_ndjson(runtime.stream_conversation(payload))
                    return
                if parsed.path == "/api/conversation/audio":
                    query = parse_qs(parsed.query)
                    session_id = query.get("session_id", ["default"])[0]
                    content_type = self.headers.get("Content-Type", "application/octet-stream")
                    audio = self._read_bytes(maximum=runtime.settings.max_audio_bytes)
                    self._send_json(
                        HTTPStatus.OK,
                        runtime.transcribe_and_converse(
                            audio,
                            content_type=content_type,
                            session_id=session_id,
                        ),
                    )
                    return
                if parsed.path == "/api/conversation/audio/chunk":
                    query = parse_qs(parsed.query)
                    session_id = query.get("session_id", ["default"])[0]
                    content_type = self.headers.get("Content-Type", "application/octet-stream")
                    audio = self._read_bytes(maximum=runtime.settings.max_audio_bytes)
                    self._send_json(
                        HTTPStatus.OK,
                        runtime.transcribe_audio_chunk(
                            audio,
                            content_type=content_type,
                            session_id=session_id,
                        ),
                    )
                    return
                if parsed.path == "/api/session/reset":
                    payload = self._read_json()
                    if not isinstance(payload, dict):
                        raise RequestError("request body must be an object")
                    runtime.reset_session(payload.get("session_id", "default"))
                    self._send_json(HTTPStatus.OK, {"status": "reset"})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            except RequestError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)})
            except ContractError as exc:
                self._send_json(HTTPStatus.BAD_GATEWAY, {"error": "invalid_model_output", "detail": str(exc)})
            except UpstreamError as exc:
                self._send_json(HTTPStatus.BAD_GATEWAY, {"error": "upstream_unavailable", "detail": str(exc)})
            except Exception as exc:  # pragma: no cover - defensive HTTP boundary
                print(f"[ai-vision-agent] unexpected error: {exc!r}", file=sys.stderr, flush=True)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal_error"})

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self._security_headers()
            self.send_header("Allow", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _read_json(self) -> Any:
            raw = self._read_bytes(maximum=runtime.settings.max_request_bytes)
            try:
                return json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RequestError("request body must be valid JSON") from exc

        def _read_bytes(self, *, maximum: int) -> bytes:
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                raise RequestError("Content-Length is required")
            try:
                length = int(raw_length)
            except ValueError as exc:
                raise RequestError("invalid Content-Length") from exc
            if length <= 0 or length > maximum:
                raise RequestError("request body exceeds size limit")
            return self.rfile.read(length)

        def _serve_live2d(self, path: str) -> None:
            if live2d_dir is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "live2d_assets_not_configured"})
                return
            relative = unquote(path.removeprefix("/live2d/"))
            if not relative or "\x00" in relative:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
                return
            root = live2d_dir.resolve()
            target = (root / relative).resolve()
            try:
                target.relative_to(root)
            except ValueError:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "invalid_asset_path"})
                return
            self._serve_file(target, cache_control="private, max-age=300")

        def _serve_file(self, path: Path, *, cache_control: str) -> None:
            try:
                if not path.is_file():
                    raise FileNotFoundError
                raw = path.read_bytes()
            except (FileNotFoundError, OSError):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
                return
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if content_type.startswith("text/") or content_type in {"application/javascript", "application/json"}:
                content_type = f"{content_type}; charset=utf-8"
            self._send_bytes(HTTPStatus.OK, raw, content_type, cache_control=cache_control)

        def _send_json(self, status: HTTPStatus, payload: Any) -> None:
            raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self._send_bytes(status, raw, "application/json; charset=utf-8", cache_control="no-store")

        def _send_ndjson(self, events: Any) -> None:
            iterator = iter(events)
            first = next(iterator)
            self.send_response(HTTPStatus.OK)
            self._security_headers()
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-transform")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            def write_event(event: Any) -> None:
                raw = json.dumps(event, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
                self.wfile.write(f"{len(raw):X}\r\n".encode("ascii"))
                self.wfile.write(raw)
                self.wfile.write(b"\r\n")
                self.wfile.flush()

            try:
                write_event(first)
                for event in iterator:
                    write_event(event)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
                return
            except Exception as exc:
                try:
                    write_event({"type": "error", "detail": str(exc)})
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True
                    return
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        def _send_bytes(
            self,
            status: HTTPStatus,
            raw: bytes,
            content_type: str,
            *,
            cache_control: str = "no-store",
        ) -> None:
            self.send_response(status)
            self._security_headers()
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(raw)

        def _security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Permissions-Policy", "camera=(self), microphone=(self)")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self'; "
                "img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self'",
            )

        def log_message(self, fmt: str, *args: object) -> None:
            sys.stderr.write(f"[ai-vision-agent] {self.address_string()} {fmt % args}\n")

    return Handler


def build_server(settings: Settings | None = None) -> ThreadingHTTPServer:
    settings = settings or Settings.from_env()
    runtime = AgentRuntime(settings)
    service_root = Path(__file__).resolve().parent.parent
    static_dir = Path(os.environ.get("AI_VISION_STATIC_DIR", service_root / "static"))
    live2d_raw = os.environ.get("AI_VISION_LIVE2D_DIR", "/live2d")
    live2d_dir = Path(live2d_raw) if live2d_raw and Path(live2d_raw).is_dir() else None
    server = ThreadingHTTPServer(
        (settings.host, settings.port),
        make_handler(runtime, static_dir=static_dir, live2d_dir=live2d_dir),
    )
    server.daemon_threads = True
    return server


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = Settings.from_env()
    parser = argparse.ArgumentParser(description="AI Vision autonomous agent runtime")
    parser.add_argument("--host", default=defaults.host)
    parser.add_argument("--port", type=int, default=defaults.port)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    settings = Settings.from_env()
    settings = Settings(**{**settings.__dict__, "host": args.host, "port": args.port})
    server = build_server(settings)
    print(
        f"ai-vision-agent listening on {settings.host}:{settings.port} "
        f"model={settings.ollama_model} mock={settings.mock_mode}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
