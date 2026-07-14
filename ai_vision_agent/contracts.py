"""Validated contracts shared by the vision, agent, voice, and UI layers."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any


EVENTS = (
    "person_entered",
    "person_left",
    "person_present",
    "person_looking_at_camera",
    "person_speaking",
    "object_appeared",
    "object_removed",
    "scene_changed",
    "no_significant_change",
)

RISK_FLAGS = (
    "possible_fall",
    "possible_fire",
    "possible_smoke",
    "blocked_camera",
    "unknown_risk",
)

EMOTIONS = ("neutral", "happy", "surprised", "concerned", "thinking")
MOTIONS = ("idle", "nod", "small_wave", "look_around", "thinking")
GAZES = ("camera", "left", "right", "down", "neutral")
VOICE_STYLES = ("normal", "cheerful", "calm", "concerned")

_REASON_CODE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")


class ContractError(ValueError):
    """Raised when model output violates an inter-service contract."""


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ContractError(f"{name} must be an object")
    return value


def _string(value: Any, name: str, *, maximum: int, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ContractError(f"{name} must be a string")
    value = " ".join(value.split())
    if not allow_empty and not value:
        raise ContractError(f"{name} must not be empty")
    if len(value) > maximum:
        raise ContractError(f"{name} exceeds {maximum} characters")
    return value


def _integer(value: Any, name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{name} must be an integer")
    if not minimum <= value <= maximum:
        raise ContractError(f"{name} must be between {minimum} and {maximum}")
    return value


def _number(value: Any, name: str, *, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result) or not minimum <= result <= maximum:
        raise ContractError(f"{name} must be between {minimum} and {maximum}")
    return result


def _clamped_number(value: Any, name: str, *, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ContractError(f"{name} must be finite")
    return max(minimum, min(maximum, result))


def _enum(value: Any, name: str, allowed: tuple[str, ...]) -> str:
    result = _string(value, name, maximum=64)
    if result not in allowed:
        raise ContractError(f"{name} must be one of {', '.join(allowed)}")
    return result


def _string_list(
    value: Any,
    name: str,
    *,
    maximum_items: int,
    item_maximum: int,
    allowed: tuple[str, ...] | None = None,
) -> list[str]:
    if not isinstance(value, list) or len(value) > maximum_items:
        raise ContractError(f"{name} must be an array with at most {maximum_items} items")
    result: list[str] = []
    for index, item in enumerate(value):
        text = _string(item, f"{name}[{index}]", maximum=item_maximum)
        if allowed is not None and text not in allowed:
            raise ContractError(f"{name}[{index}] contains unsupported value: {text}")
        if text not in result:
            result.append(text)
    return result


@dataclass(frozen=True)
class Observation:
    schema_version: str
    trace_id: str
    observed_at: str
    scene: str
    summary: str
    people_count: int
    events: list[str]
    visible_objects: list[str]
    risk_flags: list[str]
    novelty: float
    confidence: float

    @classmethod
    def from_model(
        cls,
        value: Any,
        *,
        trace_id: str,
        observed_at: str,
    ) -> "Observation":
        data = _mapping(value, "observation")
        return cls(
            schema_version="vision.observation.v1",
            trace_id=trace_id,
            observed_at=observed_at,
            scene=_string(data.get("scene"), "scene", maximum=80),
            summary=_string(data.get("summary"), "summary", maximum=400),
            people_count=_integer(data.get("people_count"), "people_count", minimum=0, maximum=20),
            events=_string_list(
                data.get("events"),
                "events",
                maximum_items=8,
                item_maximum=64,
                allowed=EVENTS,
            ),
            visible_objects=_string_list(
                data.get("visible_objects"),
                "visible_objects",
                maximum_items=20,
                item_maximum=80,
            ),
            risk_flags=_string_list(
                data.get("risk_flags"),
                "risk_flags",
                maximum_items=5,
                item_maximum=64,
                allowed=RISK_FLAGS,
            ),
            novelty=_number(data.get("novelty"), "novelty", minimum=0.0, maximum=1.0),
            confidence=_number(data.get("confidence"), "confidence", minimum=0.0, maximum=1.0),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Voice:
    style: str
    speed: float
    pitch: float

    @classmethod
    def from_model(cls, value: Any) -> "Voice":
        data = _mapping(value, "voice")
        return cls(
            style=_enum(data.get("style"), "voice.style", VOICE_STYLES),
            speed=_clamped_number(data.get("speed"), "voice.speed", minimum=0.8, maximum=1.3),
            pitch=_clamped_number(data.get("pitch"), "voice.pitch", minimum=-0.1, maximum=0.1),
        )


@dataclass(frozen=True)
class Action:
    schema_version: str
    trace_id: str
    speech: str
    emotion: str
    motion: str
    gaze: str
    voice: Voice
    tools: list[Any]
    next_observation_ms: int
    reason_code: str

    @classmethod
    def from_model(cls, value: Any, *, trace_id: str) -> "Action":
        data = _mapping(value, "action")
        tools = data.get("tools")
        if tools != []:
            raise ContractError("tools must be empty in the MVP")
        reason_code = _string(data.get("reason_code"), "reason_code", maximum=64)
        if not _REASON_CODE.fullmatch(reason_code):
            raise ContractError("reason_code must be lower snake_case")
        return cls(
            schema_version="agent.action.v1",
            trace_id=trace_id,
            speech=_string(data.get("speech"), "speech", maximum=240, allow_empty=True),
            emotion=_enum(data.get("emotion"), "emotion", EMOTIONS),
            motion=_enum(data.get("motion"), "motion", MOTIONS),
            gaze=_enum(data.get("gaze"), "gaze", GAZES),
            voice=Voice.from_model(data.get("voice")),
            tools=[],
            next_observation_ms=_integer(
                data.get("next_observation_ms"),
                "next_observation_ms",
                minimum=2_000,
                maximum=60_000,
            ),
            reason_code=reason_code,
        )

    @classmethod
    def idle(cls, trace_id: str, *, reason_code: str = "idle", next_ms: int = 5_000) -> "Action":
        return cls(
            schema_version="agent.action.v1",
            trace_id=trace_id,
            speech="",
            emotion="neutral",
            motion="idle",
            gaze="neutral",
            voice=Voice(style="normal", speed=1.0, pitch=0.0),
            tools=[],
            next_observation_ms=max(2_000, min(60_000, next_ms)),
            reason_code=reason_code,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


OBSERVATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "scene",
        "summary",
        "people_count",
        "events",
        "visible_objects",
        "risk_flags",
        "novelty",
        "confidence",
    ],
    "properties": {
        "scene": {"type": "string", "minLength": 1, "maxLength": 80},
        "summary": {"type": "string", "minLength": 1, "maxLength": 400},
        "people_count": {"type": "integer", "minimum": 0, "maximum": 20},
        "events": {
            "type": "array",
            "items": {"type": "string", "enum": list(EVENTS)},
            "maxItems": 8,
            "uniqueItems": True,
        },
        "visible_objects": {
            "type": "array",
            "items": {"type": "string", "minLength": 1, "maxLength": 80},
            "maxItems": 20,
            "uniqueItems": True,
        },
        "risk_flags": {
            "type": "array",
            "items": {"type": "string", "enum": list(RISK_FLAGS)},
            "maxItems": 5,
            "uniqueItems": True,
        },
        "novelty": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
}


ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "speech",
        "emotion",
        "motion",
        "gaze",
        "voice",
        "tools",
        "next_observation_ms",
        "reason_code",
    ],
    "properties": {
        "speech": {"type": "string", "maxLength": 240},
        "emotion": {"type": "string", "enum": list(EMOTIONS)},
        "motion": {"type": "string", "enum": list(MOTIONS)},
        "gaze": {"type": "string", "enum": list(GAZES)},
        "voice": {
            "type": "object",
            "additionalProperties": False,
            "required": ["style", "speed", "pitch"],
            "properties": {
                "style": {"type": "string", "enum": list(VOICE_STYLES)},
                "speed": {"type": "number", "minimum": 0.8, "maximum": 1.3},
                "pitch": {"type": "number", "minimum": -0.1, "maximum": 0.1},
            },
        },
        "tools": {"type": "array", "maxItems": 0},
        "next_observation_ms": {"type": "integer", "minimum": 2_000, "maximum": 60_000},
        "reason_code": {"type": "string", "pattern": "^[a-z][a-z0-9_]{1,63}$"},
    },
}
