import base64
import unittest

from ai_vision_agent.clients import UpstreamError
from ai_vision_agent.runtime import AgentRuntime, AudioCache, RequestError, Settings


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


class FakeTextOllama(FakeOllama):
    def __init__(self, responses: list[str]) -> None:
        super().__init__([])
        self.text_responses = responses

    def chat_text(self, **kwargs):
        self.calls.append(kwargs)
        return self.text_responses.pop(0)


class FakeStreamingOllama(FakeOllama):
    def __init__(self, responses: list[list[str]]) -> None:
        super().__init__([])
        self.stream_responses = responses

    def chat_text_stream(self, **kwargs):
        self.calls.append(kwargs)
        yield from self.stream_responses.pop(0)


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

    def test_pinned_backchannel_audio_survives_regular_cache_eviction(self) -> None:
        cache = AudioCache(1)
        pinned_id = "a" * 32
        cache.put(pinned_id, b"pinned", pinned=True)
        cache.put("b" * 32, b"first")
        cache.put("c" * 32, b"second")

        self.assertEqual(b"pinned", cache.get(pinned_id))
        self.assertIsNone(cache.get("b" * 32))
        self.assertEqual(b"second", cache.get("c" * 32))

    def test_cycle_refreshes_visual_context_without_tts(self) -> None:
        ollama = FakeOllama([observation()])
        voicevox = FakeVoicevox()
        runtime = AgentRuntime(self.settings(), ollama=ollama, voicevox=voicevox)

        result = runtime.cycle(self.payload())

        self.assertEqual("一人がカメラの前にいる", result["observation"]["summary"])
        self.assertEqual("", result["action"]["speech"])
        self.assertEqual("visual_context_updated", result["action"]["reason_code"])
        self.assertIsNone(result["audio_url"])
        self.assertEqual("look_around", result["action"]["motion"])
        self.assertEqual(1, len(ollama.calls))
        self.assertEqual(0, len(voicevox.calls))
        self.assertEqual([JPEG_BASE64], ollama.calls[0]["images"])

    def test_repeated_observations_remain_silent(self) -> None:
        ollama = FakeOllama([observation(), observation()])
        voicevox = FakeVoicevox()
        runtime = AgentRuntime(self.settings(), ollama=ollama, voicevox=voicevox)

        first = runtime.cycle(self.payload())
        second = runtime.cycle(self.payload())

        self.assertEqual("", first["action"]["speech"])
        self.assertEqual("", second["action"]["speech"])
        self.assertEqual("visual_context_updated", second["action"]["reason_code"])
        self.assertIsNone(second["audio_url"])
        self.assertEqual(0, len(voicevox.calls))

    def test_empty_low_novelty_scene_maps_to_valid_idle_action(self) -> None:
        empty_scene = observation("誰もいない静かな部屋")
        empty_scene.update({"people_count": 0, "events": ["no_significant_change"], "novelty": 0.1})
        runtime = AgentRuntime(
            self.settings(),
            ollama=FakeOllama([empty_scene]),
            voicevox=FakeVoicevox(),
        )

        result = runtime.cycle(self.payload("empty-scene"))

        self.assertEqual("idle", result["action"]["motion"])
        self.assertEqual("neutral", result["action"]["gaze"])
        self.assertEqual("", result["action"]["speech"])

    def test_cycle_normalizes_bounded_visual_context_before_validation(self) -> None:
        noisy = observation("長い観測です")
        noisy.update({
            "scene": "very long scene " * 20,
            "events": ["unsupported_event", "person_present", "person_present"],
            "visible_objects": ["x" * 120, "x" * 120, 123],
            "risk_flags": ["unsupported_risk"],
        })
        runtime = AgentRuntime(
            self.settings(),
            ollama=FakeOllama([noisy]),
            voicevox=FakeVoicevox(),
        )

        result = runtime.cycle(self.payload("normalized-scene"))

        self.assertLessEqual(len(result["observation"]["scene"]), 80)
        self.assertEqual(["person_present"], result["observation"]["events"])
        self.assertEqual([], result["observation"]["risk_flags"])
        self.assertEqual(1, len(result["observation"]["visible_objects"]))
        self.assertEqual(80, len(result["observation"]["visible_objects"][0]))

    def test_tts_failure_keeps_visual_action(self) -> None:
        runtime = AgentRuntime(
            self.settings(always_speak=True),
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

    def test_conversation_uses_9b_model_and_tts(self) -> None:
        deep = FakeOllama([action("いい調子だよ。今日は何を進めようか？")])
        fast = FakeOllama([])
        voicevox = FakeVoicevox()
        runtime = AgentRuntime(
            self.settings(),
            ollama=deep,
            fast_ollama=fast,
            voicevox=voicevox,
            transcriber=FakeTranscriber(),
        )

        result = runtime.conversation({"session_id": "talk", "text": "今日の調子はどう？"})

        self.assertEqual("deep", result["route"])
        self.assertEqual("qwen3.5:9b", result["model"])
        self.assertEqual("いい調子だよ。今日は何を進めようか？", result["action"]["speech"])
        self.assertEqual(1, len(deep.calls))
        self.assertEqual([], fast.calls)
        self.assertIsNotNone(result["audio_url"])

    def test_visual_question_uses_deep_model_and_cached_observation(self) -> None:
        deep = FakeOllama([observation("机に赤い本がある"), action("直近の観測では赤い本が見えたよ。")])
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
        self.assertIn("Latest visual context", deep.calls[-1]["prompt"])
        self.assertIn("机に赤い本がある", deep.calls[-1]["prompt"])

    def test_audio_is_transcribed_then_routed_to_conversation(self) -> None:
        transcriber = FakeTranscriber("こんにちは、元気？")
        runtime = AgentRuntime(
            self.settings(tts_enabled=False),
            ollama=FakeOllama([action("元気だよ。話せてうれしい。")] ),
            fast_ollama=FakeOllama([]),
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

    def test_duplicate_audio_transcript_is_ignored_before_second_reply(self) -> None:
        transcriber = FakeTranscriber("同じ音声です")
        deep = FakeOllama([action("一度だけ返事します。")])
        runtime = AgentRuntime(
            self.settings(tts_enabled=False),
            ollama=deep,
            fast_ollama=FakeOllama([]),
            voicevox=FakeVoicevox(),
            transcriber=transcriber,
        )

        first = runtime.transcribe_and_converse(
            b"first-wav",
            content_type="audio/wav",
            session_id="duplicate-audio",
        )
        second = runtime.transcribe_and_converse(
            b"second-wav",
            content_type="audio/wav",
            session_id="duplicate-audio",
        )

        self.assertEqual("一度だけ返事します。", first["action"]["speech"])
        self.assertTrue(second["ignored"])
        self.assertEqual("duplicate_audio_transcript", second["ignore_reason"])
        self.assertEqual(1, len(deep.calls))

    def test_text_model_receives_role_history_separately_from_latest_turn(self) -> None:
        deep = FakeTextOllama(["最初の返事です。", "次の話題に答えます。"])
        runtime = AgentRuntime(
            self.settings(tts_enabled=False),
            ollama=deep,
            fast_ollama=FakeOllama([]),
            voicevox=FakeVoicevox(),
        )

        runtime.conversation({"session_id": "role-history", "text": "最初の話題です"})
        runtime.conversation({"session_id": "role-history", "text": "次の話題です"})

        latest_call = deep.calls[-1]
        self.assertIn('Latest user utterance: "次の話題です"', latest_call["prompt"])
        self.assertEqual("user", latest_call["history"][0]["role"])
        self.assertEqual("assistant", latest_call["history"][1]["role"])

    def test_audio_chunks_accumulate_before_streamed_9b_reply(self) -> None:
        transcriber = FakeTranscriber("最初の断片")
        deep = FakeStreamingOllama([["内容のある", "返答です。", "続きを説明します。"]])
        fast = FakeOllama([
            {"choice": "un"},
            {"choice": "none"},
            {"choice": "thinking"},
        ])
        runtime = AgentRuntime(
            self.settings(tts_enabled=False),
            ollama=deep,
            fast_ollama=fast,
            voicevox=FakeVoicevox(),
            transcriber=transcriber,
        )

        first = runtime.transcribe_audio_chunk(
            b"first", content_type="audio/wav", session_id="chunk-talk"
        )
        transcriber.text = "次の断片"
        second = runtime.transcribe_audio_chunk(
            b"second", content_type="audio/wav", session_id="chunk-talk"
        )
        events = list(runtime.stream_conversation({
            "session_id": "chunk-talk",
            "use_pending_audio": True,
        }))

        self.assertEqual("最初の断片", first["accumulated_text"])
        self.assertEqual("最初の断片 次の断片", second["accumulated_text"])
        self.assertEqual("最初の断片 次の断片", events[0]["input_text"])
        self.assertEqual("qwen3.5:9b", events[0]["model"])
        self.assertEqual("thinking", events[0]["backchannel"]["key"])
        self.assertEqual("内容のある返答です。続きを説明します。", events[-1]["action"]["speech"])
        self.assertEqual("done", events[-1]["type"])
        self.assertEqual(1, len(deep.calls))
        self.assertEqual(3, len(fast.calls))

    def test_interrupted_stream_replaces_unheard_reply_and_replans(self) -> None:
        deep = FakeStreamingOllama([
            ["まだ説明の途中です。", "この部分は聞かれていません。"],
            ["うん、割り込みの内容から続けるね。"],
        ])
        fast = FakeOllama([{"choice": "none"}, {"choice": "none"}])
        runtime = AgentRuntime(
            self.settings(tts_enabled=False),
            ollama=deep,
            fast_ollama=fast,
            voicevox=FakeVoicevox(),
        )

        list(runtime.stream_conversation({
            "session_id": "barge-in",
            "text": "最初の質問",
        }))
        events = list(runtime.stream_conversation({
            "session_id": "barge-in",
            "text": "途中だけど補足するね",
            "interrupted_turn": {
                "user_text": "最初の質問",
                "assistant_spoken": "まだ説明の途中です。",
            },
        }))

        self.assertTrue(events[0]["resumed_after_interrupt"])
        self.assertIn("すでに聞こえた発話は確定済み", deep.calls[-1]["prompt"])
        self.assertIn("途中だけど補足するね", deep.calls[-1]["prompt"])
        self.assertEqual(
            [
                {"role": "user", "content": "最初の質問"},
                {
                    "role": "assistant",
                    "content": "まだ説明の途中です。",
                    "model": "qwen3.5:9b",
                },
            ],
            deep.calls[-1]["history"],
        )
        self.assertIn("ai_vision_agent_interruptions_total 1", runtime.metrics.render())

    def test_interrupted_turn_validation_is_bounded(self) -> None:
        with self.assertRaisesRegex(RequestError, "interrupted_turn fields"):
            AgentRuntime._validate_interrupted_turn({"user_text": "話", "assistant_spoken": 1})
        with self.assertRaisesRegex(RequestError, "assistant_spoken exceeds"):
            AgentRuntime._validate_interrupted_turn({
                "user_text": "話",
                "assistant_spoken": "長" * 501,
            })

    def test_conversation_prompt_keeps_uncertainty_in_character(self) -> None:
        runtime = AgentRuntime(
            self.settings(),
            ollama=FakeOllama([]),
            voicevox=FakeVoicevox(),
        )

        prompt = runtime._conversation_system_prompt()

        self.assertIn("不確かさは内部で判断", prompt)
        self.assertIn("確認できる範囲では", prompt)
        self.assertIn("免責調の前置き", prompt)
        self.assertIn("要点だけ", prompt)
        self.assertIn("予告で一文を使わず", prompt)

    def test_sentence_extraction_keeps_incomplete_tail(self) -> None:
        sentences, remaining = AgentRuntime._extract_complete_sentences(
            "最初の文です。次も質問ですか？まだ途中"
        )

        self.assertEqual(["最初の文です。", "次も質問ですか？"], sentences)
        self.assertEqual("まだ途中", remaining)

    def test_sentence_extraction_emits_long_clause_but_keeps_short_comma(self) -> None:
        sentences, remaining = AgentRuntime._extract_complete_sentences(
            "まず、これは十分に長い前置きのまとまりなので、次の話"
        )

        self.assertEqual(["まず、これは十分に長い前置きのまとまりなので、"], sentences)
        self.assertEqual("次の話", remaining)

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
