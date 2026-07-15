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


class FakeTranscriber:
    def __init__(self, text: str = "今日の調子はどう？") -> None:
        self.text = text
        self.calls: list[dict[str, object]] = []

    def transcribe(self, audio, *, content_type, language="ja"):
        self.calls.append({"audio": audio, "content_type": content_type, "language": language})
        return {"text": self.text, "language": language, "inference_ms": 10}

    def status(self):
        return {"ok": True, "model": "small"}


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

    def test_always_speak_uses_observation_summary_when_model_is_silent(self) -> None:
        voicevox = FakeVoicevox()
        runtime = AgentRuntime(
            self.settings(always_speak=True),
            ollama=FakeOllama([observation("机の上にノートPCがある"), action("")]),
            voicevox=voicevox,
        )

        result = runtime.cycle(self.payload())

        self.assertEqual(
            "今の様子を確認しました。机の上にノートPCがある",
            result["action"]["speech"],
        )
        self.assertEqual("speech_test_fallback", result["action"]["reason_code"])
        self.assertEqual(result["action"]["speech"], voicevox.calls[0]["text"])
        self.assertIsNotNone(result["audio_url"])

    def test_always_speak_does_not_suppress_repeated_speech(self) -> None:
        ollama = FakeOllama([
            observation(),
            action("同じ状況を確認しました。"),
            observation(),
            action("同じ状況を確認しました。"),
        ])
        voicevox = FakeVoicevox()
        runtime = AgentRuntime(self.settings(always_speak=True), ollama=ollama, voicevox=voicevox)

        first = runtime.cycle(self.payload())
        second = runtime.cycle(self.payload())

        self.assertEqual("同じ状況を確認しました。", first["action"]["speech"])
        self.assertEqual("同じ状況を確認しました。", second["action"]["speech"])
        self.assertEqual(2, len(voicevox.calls))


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

        test_prompt = AgentRuntime(
            self.settings(always_speak=True),
            ollama=FakeOllama([]),
            voicevox=FakeVoicevox(),
        )._decision_system_prompt()
        self.assertIn("動作確認モード", test_prompt)
        self.assertIn("speechを空文字列にしない", test_prompt)

    def test_invalid_image_is_rejected_before_inference(self) -> None:
        ollama = FakeOllama([])
        runtime = AgentRuntime(self.settings(), ollama=ollama, voicevox=FakeVoicevox())
        payload = self.payload()
        payload["image_base64"] = base64.b64encode(b"not a jpeg").decode("ascii")

        with self.assertRaisesRegex(RequestError, "does not match"):
            runtime.cycle(payload)
        self.assertEqual([], ollama.calls)

    def test_short_conversation_uses_fast_model_and_tts(self) -> None:
        deep = FakeOllama([])
        fast = FakeOllama([action("いい調子だよ。今日は何を進めようか？")])
        voicevox = FakeVoicevox()
        runtime = AgentRuntime(
            self.settings(),
            ollama=deep,
            fast_ollama=fast,
            voicevox=voicevox,
            transcriber=FakeTranscriber(),
        )

        result = runtime.conversation({"session_id": "talk", "text": "今日の調子はどう？"})

        self.assertEqual("fast", result["route"])
        self.assertEqual("qwen3.5:2b", result["model"])
        self.assertEqual("いい調子だよ。今日は何を進めようか？", result["action"]["speech"])
        self.assertEqual(1, len(fast.calls))
        self.assertEqual([], deep.calls)
        self.assertIsNotNone(result["audio_url"])

    def test_visual_question_uses_deep_model_and_cached_observation(self) -> None:
        deep = FakeOllama([observation("机に赤い本がある"), action("赤い本が見えます。"), action("直近の観測では赤い本が見えたよ。")])
        runtime = AgentRuntime(
            self.settings(tts_enabled=False),
            ollama=deep,
            fast_ollama=FakeOllama([]),
            voicevox=FakeVoicevox(),
            transcriber=FakeTranscriber(),
        )
        runtime.cycle(self.payload("visual-talk"))

        result = runtime.conversation({"session_id": "visual-talk", "text": "カメラには何が見えてる？"})

        self.assertEqual("deep", result["route"])
        self.assertEqual("机に赤い本がある", result["visual_context"]["summary"])
        self.assertIn("Visual context", deep.calls[-1]["prompt"])

    def test_audio_is_transcribed_then_routed_to_conversation(self) -> None:
        transcriber = FakeTranscriber("こんにちは、元気？")
        runtime = AgentRuntime(
            self.settings(tts_enabled=False),
            ollama=FakeOllama([]),
            fast_ollama=FakeOllama([action("元気だよ。話せてうれしい。")]),
            voicevox=FakeVoicevox(),
            transcriber=transcriber,
        )

        result = runtime.transcribe_and_converse(
            b"fake-webm",
            content_type="audio/webm;codecs=opus",
            session_id="audio-talk",
        )

        self.assertEqual("こんにちは、元気？", result["transcript"]["text"])
        self.assertEqual("元気だよ。話せてうれしい。", result["action"]["speech"])
        self.assertEqual("audio/webm;codecs=opus", transcriber.calls[0]["content_type"])

    def test_conversation_reply_removes_an_exact_echo_of_user_text(self) -> None:
        cleaned = AgentRuntime._clean_conversation_reply(
            "「今日もよろしく。短く返事して。」 「もちろん。今日もよろしくね。」",
            user_text="今日もよろしく。短く返事して。",
        )

        self.assertEqual("もちろん。今日もよろしくね。", cleaned)

    def test_empty_echo_fallback_stays_conversational(self) -> None:
        cleaned = AgentRuntime._clean_conversation_reply(
            "「今日もよろしく。短く返事して。」",
            user_text="今日もよろしく。短く返事して。",
        )

        self.assertEqual("", cleaned)
        self.assertEqual(
            "もちろん。今日もよろしくね。",
            AgentRuntime._empty_conversation_fallback("今日もよろしく。短く返事して。"),
        )


if __name__ == "__main__":
    unittest.main()
