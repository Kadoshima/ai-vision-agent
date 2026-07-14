import base64
import unittest

from ai_vision_agent.clients import UpstreamError
from ai_vision_agent.runtime import AgentRuntime, RequestError, Settings


JPEG_BASE64 = base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii")


def observation(summary: str = "一人がカメラの前にいる") -> dict[str, object]:
    return {
        "scene": "laboratory",
        "summary": summary,
        "people_count": 1,
        "events": ["person_present"],
        "visible_objects": ["laptop"],
        "risk_flags": [],
        "novelty": 0.8,
        "confidence": 0.95,
    }


def action(speech: str = "こんにちは。") -> dict[str, object]:
    return {
        "speech": speech,
        "emotion": "happy",
        "motion": "small_wave",
        "gaze": "camera",
        "voice": {"style": "cheerful", "speed": 1.05, "pitch": 0.01},
        "tools": [],
        "next_observation_ms": 5_000,
        "reason_code": "greet_present_person",
    }


class FakeOllama:
    def __init__(self, responses: list[dict[str, object]]) -> None:
        self.responses = responses
        self.calls: list[dict[str, object]] = []

    def chat_json(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)

    def status(self):
        return {"ok": True, "model_available": True}


class FakeVoicevox:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[dict[str, object]] = []

    def synthesize(self, text, *, style, speed, pitch):
        self.calls.append({"text": text, "style": style, "speed": speed, "pitch": pitch})
        if self.fail:
            raise UpstreamError("voice unavailable")
        return b"RIFF\x00\x00\x00\x00WAVE"

    def status(self):
        return {"ok": not self.fail, "version": "test"}


class RuntimeTest(unittest.TestCase):
    def settings(self, **overrides) -> Settings:
        values = {
            **Settings().__dict__,
            "tts_enabled": True,
            "mock_mode": False,
            "repetition_window_seconds": 60,
            **overrides,
        }
        return Settings(**values)

    def payload(self, session_id: str = "test-session") -> dict[str, str]:
        return {
            "session_id": session_id,
            "mime_type": "image/jpeg",
            "image_base64": JPEG_BASE64,
        }

    def test_cycle_runs_observation_decision_and_tts(self) -> None:
        ollama = FakeOllama([observation(), action()])
        voicevox = FakeVoicevox()
        runtime = AgentRuntime(self.settings(), ollama=ollama, voicevox=voicevox)

        result = runtime.cycle(self.payload())

        self.assertEqual("一人がカメラの前にいる", result["observation"]["summary"])
        self.assertEqual("こんにちは。", result["action"]["speech"])
        self.assertRegex(result["audio_url"], r"^/api/audio/[a-f0-9]{32}\.wav$")
        trace_id = result["trace_id"]
        self.assertTrue(runtime.audio.get(trace_id).startswith(b"RIFF"))
        self.assertEqual(2, len(ollama.calls))
        self.assertEqual(1, len(voicevox.calls))
        self.assertEqual([JPEG_BASE64], ollama.calls[0]["images"])
        self.assertIsNone(ollama.calls[1].get("images"))

    def test_repeated_speech_is_suppressed(self) -> None:
        ollama = FakeOllama([observation(), action(), observation(), action()])
        voicevox = FakeVoicevox()
        runtime = AgentRuntime(self.settings(), ollama=ollama, voicevox=voicevox)

        first = runtime.cycle(self.payload())
        second = runtime.cycle(self.payload())

        self.assertEqual("こんにちは。", first["action"]["speech"])
        self.assertEqual("", second["action"]["speech"])
        self.assertEqual("repetition_suppressed", second["action"]["reason_code"])
        self.assertIsNone(second["audio_url"])
        self.assertEqual(1, len(voicevox.calls))

    def test_tts_failure_keeps_visual_action(self) -> None:
        runtime = AgentRuntime(
            self.settings(),
            ollama=FakeOllama([observation(), action()]),
            voicevox=FakeVoicevox(fail=True),
        )

        result = runtime.cycle(self.payload())

        self.assertEqual("small_wave", result["action"]["motion"])
        self.assertIsNone(result["audio_url"])
        self.assertEqual(1, len(result["warnings"]))

    def test_observation_prompt_requires_qwen35_typed_contract(self) -> None:
        prompt = AgentRuntime._observation_prompt()

        for field in ("scene", "summary", "people_count", "events", "visible_objects", "risk_flags", "novelty", "confidence"):
            self.assertIn(field, prompt)
        self.assertIn("8キーを全て", prompt)
        self.assertIn("JSON配列", prompt)
        self.assertIn("risk_flagsは空配列", prompt)

    def test_decision_prompt_requires_qwen35_typed_contract(self) -> None:
        runtime = AgentRuntime(
            self.settings(),
            ollama=FakeOllama([]),
            voicevox=FakeVoicevox(),
        )
        prompt = runtime._decision_system_prompt()

        self.assertIn("reason_codeの8キー", prompt)
        self.assertIn("styleはnormal, cheerful, calm", prompt)
        self.assertIn("dialogueなど別名キー", prompt)

    def test_invalid_image_is_rejected_before_inference(self) -> None:
        ollama = FakeOllama([])
        runtime = AgentRuntime(self.settings(), ollama=ollama, voicevox=FakeVoicevox())
        payload = self.payload()
        payload["image_base64"] = base64.b64encode(b"not a jpeg").decode("ascii")

        with self.assertRaisesRegex(RequestError, "does not match"):
            runtime.cycle(payload)
        self.assertEqual([], ollama.calls)


if __name__ == "__main__":
    unittest.main()
