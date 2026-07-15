"""HTTP clients for Ollama, speech recognition, and VOICEVOX."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from collections.abc import Iterator
from typing import Any


class UpstreamError(RuntimeError):
    """Raised when an inference or voice upstream is unavailable or malformed."""


def _request(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    content_type: str | None = None,
    timeout: float,
) -> tuple[bytes, str]:
    headers = {"Accept": "application/json"}
    if content_type:
        headers["Content-Type"] = content_type
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read(), response.headers.get_content_type()
    except urllib.error.HTTPError as exc:
        detail = exc.read(2_048).decode("utf-8", errors="replace").strip()
        raise UpstreamError(f"{url} returned HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise UpstreamError(f"{url} request failed: {exc}") from exc


def _json_request(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float,
) -> Any:
    body = None
    content_type = None
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        content_type = "application/json"
    raw, _ = _request(url, method=method, body=body, content_type=content_type, timeout=timeout)
    try:
        return json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UpstreamError(f"{url} returned invalid JSON") from exc


def _parse_model_json(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        raise UpstreamError("model content must be a JSON object or string")
    text = value.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        result = json.loads(text)
    except json.JSONDecodeError as exc:
        raise UpstreamError("model returned invalid JSON content") from exc
    if not isinstance(result, dict):
        raise UpstreamError("model JSON content must be an object")
    return result


@dataclass(frozen=True)
class OllamaClient:
    base_url: str
    model: str
    timeout_seconds: float = 120.0
    keep_alive: str = "30m"
    num_ctx: int = 8_192

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_url", self.base_url.rstrip("/"))

    def chat_json(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        images: list[str] | None = None,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        user_message: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            user_message["images"] = images
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                user_message,
            ],
            "format": schema,
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": temperature,
                "num_ctx": self.num_ctx,
            },
        }
        response = _json_request(
            f"{self.base_url}/api/chat",
            method="POST",
            payload=payload,
            timeout=self.timeout_seconds,
        )
        if not isinstance(response, dict):
            raise UpstreamError("Ollama response must be an object")
        message = response.get("message")
        if not isinstance(message, dict) or "content" not in message:
            raise UpstreamError("Ollama response is missing message.content")
        return _parse_model_json(message["content"])

    def chat_text(
        self,
        *,
        system: str,
        prompt: str,
        history: list[dict[str, str]] | None = None,
        temperature: float = 0.3,
    ) -> str:
        messages: list[dict[str, str]] = [{"role": "system", "content": system}]
        for item in history or []:
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content.strip()})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": temperature,
                "num_ctx": self.num_ctx,
            },
        }
        response = _json_request(
            f"{self.base_url}/api/chat",
            method="POST",
            payload=payload,
            timeout=self.timeout_seconds,
        )
        if not isinstance(response, dict):
            raise UpstreamError("Ollama response must be an object")
        message = response.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise UpstreamError("Ollama response is missing message.content")
        text = " ".join(message["content"].split()).strip()
        if not text:
            raise UpstreamError("model returned an empty text response")
        return text

    def chat_text_stream(
        self,
        *,
        system: str,
        prompt: str,
        history: list[dict[str, str]] | None = None,
        temperature: float = 0.3,
    ) -> Iterator[str]:
        """Yield Ollama response text as soon as each streamed chunk arrives."""
        messages: list[dict[str, str]] = [{"role": "system", "content": system}]
        for item in history or []:
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content.strip()})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": temperature,
                "num_ctx": self.num_ctx,
            },
        }
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=body,
            headers={"Accept": "application/x-ndjson", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                received = False
                for raw_line in response:
                    if not raw_line.strip():
                        continue
                    try:
                        item = json.loads(raw_line)
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise UpstreamError("Ollama stream returned invalid NDJSON") from exc
                    if not isinstance(item, dict):
                        raise UpstreamError("Ollama stream item must be an object")
                    if item.get("error"):
                        raise UpstreamError(f"Ollama stream failed: {item['error']}")
                    message = item.get("message")
                    content = message.get("content") if isinstance(message, dict) else None
                    if isinstance(content, str) and content:
                        received = True
                        yield content
                if not received:
                    raise UpstreamError("model returned an empty text stream")
        except urllib.error.HTTPError as exc:
            detail = exc.read(2_048).decode("utf-8", errors="replace").strip()
            raise UpstreamError(
                f"{self.base_url}/api/chat returned HTTP {exc.code}: {detail}"
            ) from exc
        except UpstreamError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise UpstreamError(f"{self.base_url}/api/chat stream failed: {exc}") from exc

    def status(self) -> dict[str, Any]:
        version = _json_request(f"{self.base_url}/api/version", timeout=min(self.timeout_seconds, 5.0))
        tags = _json_request(f"{self.base_url}/api/tags", timeout=min(self.timeout_seconds, 10.0))
        models = []
        if isinstance(tags, dict) and isinstance(tags.get("models"), list):
            models = [str(item.get("name", "")) for item in tags["models"] if isinstance(item, dict)]
        requested = self.model
        available = requested in models or any(name.split(":", 1)[0] == requested for name in models)
        return {
            "ok": available,
            "version": version.get("version") if isinstance(version, dict) else None,
            "model": requested,
            "model_available": available,
            "models": models,
        }


@dataclass(frozen=True)
class VoicevoxClient:
    base_url: str
    speaker: int = 3
    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_url", self.base_url.rstrip("/"))

    def synthesize(self, text: str, *, style: str, speed: float, pitch: float) -> bytes:
        query_string = urllib.parse.urlencode({"text": text, "speaker": self.speaker})
        raw_query, _ = _request(
            f"{self.base_url}/audio_query?{query_string}",
            method="POST",
            body=b"",
            timeout=self.timeout_seconds,
        )
        try:
            query = json.loads(raw_query)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise UpstreamError("VOICEVOX audio_query returned invalid JSON") from exc
        if not isinstance(query, dict):
            raise UpstreamError("VOICEVOX audio_query must return an object")
        query["speedScale"] = speed
        query["pitchScale"] = pitch
        style_intonation = {
            "normal": 1.0,
            "cheerful": 1.15,
            "calm": 0.9,
            "concerned": 0.95,
        }
        query["intonationScale"] = style_intonation.get(style, 1.0)
        synthesis_query = urllib.parse.urlencode({"speaker": self.speaker})
        audio, content_type = _request(
            f"{self.base_url}/synthesis?{synthesis_query}",
            method="POST",
            body=json.dumps(query, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
            content_type="application/json",
            timeout=self.timeout_seconds,
        )
        if content_type not in {"audio/wav", "audio/x-wav", "application/octet-stream"}:
            raise UpstreamError(f"VOICEVOX returned unexpected content type: {content_type}")
        if not audio.startswith(b"RIFF"):
            raise UpstreamError("VOICEVOX returned an invalid WAV payload")
        return audio

    def status(self) -> dict[str, Any]:
        raw, _ = _request(f"{self.base_url}/version", timeout=min(self.timeout_seconds, 5.0))
        version = raw.decode("utf-8", errors="replace").strip().strip('"')
        return {"ok": bool(version), "version": version, "speaker": self.speaker}


@dataclass(frozen=True)
class FasterWhisperClient:
    base_url: str
    timeout_seconds: float = 60.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_url", self.base_url.rstrip("/"))

    def transcribe(self, audio: bytes, *, content_type: str, language: str = "ja") -> dict[str, Any]:
        query = urllib.parse.urlencode({"language": language})
        raw, _ = _request(
            f"{self.base_url}/transcribe?{query}",
            method="POST",
            body=audio,
            content_type=content_type,
            timeout=self.timeout_seconds,
        )
        try:
            result = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise UpstreamError("faster-whisper returned invalid JSON") from exc
        if not isinstance(result, dict) or not isinstance(result.get("text"), str):
            raise UpstreamError("faster-whisper response is missing text")
        return result

    def status(self) -> dict[str, Any]:
        result = _json_request(f"{self.base_url}/readyz", timeout=min(self.timeout_seconds, 5.0))
        if not isinstance(result, dict):
            raise UpstreamError("faster-whisper readiness response must be an object")
        return result
