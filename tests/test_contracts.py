import json
import unittest
from pathlib import Path

from ai_vision_agent.contracts import (
    ACTION_SCHEMA,
    OBSERVATION_SCHEMA,
    Action,
    ContractError,
    Observation,
)


SERVICE_ROOT = Path(__file__).resolve().parents[1]


class ContractTest(unittest.TestCase):
    def test_observation_accepts_valid_model_output(self) -> None:
        observation = Observation.from_model(
            {
                "scene": "laboratory",
                "summary": "一人が机にいる",
                "people_count": 1,
                "events": ["person_present"],
                "visible_objects": ["laptop"],
                "risk_flags": [],
                "novelty": 0.4,
                "confidence": 0.91,
            },
            trace_id="a" * 32,
            observed_at="2026-07-13T00:00:00Z",
        )
        self.assertEqual("vision.observation.v1", observation.schema_version)
        self.assertEqual(1, observation.people_count)
        self.assertEqual(["person_present"], observation.events)

    def test_observation_rejects_unknown_event(self) -> None:
        with self.assertRaisesRegex(ContractError, "unsupported value"):
            Observation.from_model(
                {
                    "scene": "laboratory",
                    "summary": "一人が机にいる",
                    "people_count": 1,
                    "events": ["identify_person"],
                    "visible_objects": [],
                    "risk_flags": [],
                    "novelty": 0.4,
                    "confidence": 0.91,
                },
                trace_id="a" * 32,
                observed_at="2026-07-13T00:00:00Z",
            )

    def test_action_rejects_tools_in_mvp(self) -> None:
        with self.assertRaisesRegex(ContractError, "tools must be empty"):
            Action.from_model(
                {
                    "speech": "実行します",
                    "emotion": "neutral",
                    "motion": "idle",
                    "gaze": "camera",
                    "voice": {"style": "normal", "speed": 1.0, "pitch": 0.0},
                    "tools": [{"name": "shell"}],
                    "next_observation_ms": 5_000,
                    "reason_code": "unsafe_tool",
                },
                trace_id="b" * 32,
            )

    def test_action_clamps_voice_controls_to_safe_range(self) -> None:
        action = Action.from_model(
            {
                "speech": "確認しました",
                "emotion": "neutral",
                "motion": "nod",
                "gaze": "camera",
                "voice": {"style": "normal", "speed": 2.0, "pitch": -0.5},
                "tools": [],
                "next_observation_ms": 5_000,
                "reason_code": "observation_acknowledged",
            },
            trace_id="c" * 32,
        )
        self.assertEqual(1.3, action.voice.speed)
        self.assertEqual(-0.1, action.voice.pitch)

    def test_checked_in_schemas_match_runtime_schemas(self) -> None:
        cases = (
            ("vision.observation.v1.schema.json", OBSERVATION_SCHEMA),
            ("agent.action.v1.schema.json", ACTION_SCHEMA),
        )
        for filename, expected in cases:
            with self.subTest(filename=filename):
                loaded = json.loads((SERVICE_ROOT / "schemas" / filename).read_text())
                self.assertEqual(expected["type"], loaded["type"])
                self.assertEqual(expected["additionalProperties"], loaded["additionalProperties"])
                self.assertEqual(expected["required"], loaded["required"])
                self.assertEqual(expected["properties"], loaded["properties"])


if __name__ == "__main__":
    unittest.main()
