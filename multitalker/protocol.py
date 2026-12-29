import json
from typing import Any

from fastapi import WebSocketDisconnect


class StreamProtocolError(Exception):
    def __init__(self, code: str, message: str, close_code: int = 1003):
        super().__init__(message)
        self.code = code
        self.close_code = close_code


def parse_control(message: dict[str, Any]) -> dict[str, Any]:
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message.get("code", 1000))
    text = message.get("text")
    if not isinstance(text, str) or len(text.encode()) > 4096:
        raise StreamProtocolError("invalid_control", "Expected a small JSON control message")
    try:
        value = json.loads(text)
    except (ValueError, TypeError) as error:
        raise StreamProtocolError("invalid_control", "Invalid control JSON") from error
    if not isinstance(value, dict):
        raise StreamProtocolError("invalid_control", "Control message must be an object")
    return value


def wire_segments(segments: list[dict[str, Any]], session_id: str, final: bool) -> list[dict[str, Any]]:
    result = []
    occurrences: dict[str, int] = {}
    for segment in segments:
        start_ms = round(segment["start"] * 1000)
        key = f'{segment["speaker"]}:{start_ms}'
        occurrence = occurrences.get(key, 0)
        occurrences[key] = occurrence + 1
        result.append({**segment, "id": f"{session_id}:{key}:{occurrence}",
                       "startMs": start_ms, "endMs": round(segment["end"] * 1000),
                       "isFinal": final})
    return result
