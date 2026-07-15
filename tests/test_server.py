import base64
import json
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

from ai_vision_agent.runtime import AgentRuntime, Settings
from ai_vision_agent.server import make_handler


SERVICE_ROOT = Path(__file__).resolve().parents[1]
JPEG_BASE64 = base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii")


class ServerHarness:
    def __init__(self) -> None:
        settings = Settings(mock_mode=True, tts_enabled=False)
        self.runtime = AgentRuntime(settings)
        handler = make_handler(
            self.runtime,
            static_dir=SERVICE_ROOT / "static",
            live2d_dir=None,
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def port(self) -> int:
        return int(self.server.server_address[1])

    def request(self, method: str, path: str, body=None):
        headers = {}
        raw = None
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        connection = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.request(method, path, body=raw, headers=headers)
            response = connection.getresponse()
            payload = response.read()
            return response.status, dict(response.getheaders()), payload
        finally:
            connection.close()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


class ServerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.harness = ServerHarness()

    def tearDown(self) -> None:
        self.harness.close()

    def test_health_and_static_ui(self) -> None:
        status, headers, raw = self.harness.request("GET", "/healthz")
        self.assertEqual(200, status)
        self.assertEqual("nosniff", headers["X-Content-Type-Options"])
        self.assertEqual("ok", json.loads(raw)["status"])

        status, headers, raw = self.harness.request("GET", "/")
        self.assertEqual(200, status)
        self.assertIn("text/html", headers["Content-Type"])
        self.assertIn(b"AI Vision Agent", raw)
        self.assertIn("株式会社Live2D".encode(), raw)

    def test_mock_cycle_and_audio_absence(self) -> None:
        status, _, raw = self.harness.request(
            "POST",
            "/api/cycle",
            {
                "session_id": "browser-test",
                "mime_type": "image/jpeg",
                "image_base64": JPEG_BASE64,
            },
        )
        result = json.loads(raw)
        self.assertEqual(200, status)
        self.assertEqual("mock_laboratory", result["observation"]["scene"])
        self.assertIsNone(result["audio_url"])

    def test_mock_text_conversation(self) -> None:
        status, headers, raw = self.harness.request(
            "POST",
            "/api/conversation",
            {"session_id": "browser-talk", "text": "テスト会話"},
        )
        result = json.loads(raw)

        self.assertEqual(200, status)
        self.assertEqual("『テスト会話』と聞こえました。", result["action"]["speech"])
        self.assertEqual("deep", result["route"])
        self.assertEqual("no-store", headers["Cache-Control"])

    def test_mock_conversation_stream_is_ndjson(self) -> None:
        status, headers, raw = self.harness.request(
            "POST",
            "/api/conversation/stream",
            {"session_id": "browser-stream", "text": "ストリームのテスト"},
        )
        events = [json.loads(line) for line in raw.splitlines()]

        self.assertEqual(200, status)
        self.assertIn("application/x-ndjson", headers["Content-Type"])
        self.assertEqual("start", events[0]["type"])
        self.assertEqual("text_delta", events[1]["type"])
        self.assertEqual("done", events[-1]["type"])

    def test_live2d_traversal_is_not_served(self) -> None:
        status, _, _ = self.harness.request("GET", "/live2d/../../README.md")
        self.assertEqual(404, status)


if __name__ == "__main__":
    unittest.main()
