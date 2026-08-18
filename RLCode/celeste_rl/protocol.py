"""Strict ZeroMQ wire protocol for the Celeste task bridge."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import zmq

PROTOCOL_VERSION: Final = 2
CONTROL_FIELDS: Final = ("move_x", "move_y", "jump", "dash", "grab")
ACTION_NVECS: Final = np.asarray((3, 3, 2, 2, 2), dtype=np.int64)
ACTION_SPACE_SPEC: Final = {
    "type": "multidiscrete",
    "components": [
        {"name": "move_x", "values": [-1, 0, 1]},
        {"name": "move_y", "values": [-1, 0, 1]},
        {"name": "jump", "values": [False, True]},
        {"name": "dash", "values": [False, True]},
        {"name": "grab", "values": [False, True]},
    ],
}
NEUTRAL_ACTION: Final = np.asarray((1, 1, 0, 0, 0), dtype=np.int64)
IMAGE_SHAPE: Final = (64, 64, 3)
IMAGE_BYTES: Final = int(np.prod(IMAGE_SHAPE))


class BridgeError(RuntimeError):
    """Base error for bridge transport and protocol failures."""


class BridgeTimeout(BridgeError):
    """The game did not answer within the configured timeout."""


class ProtocolError(BridgeError):
    """The game returned a malformed or inconsistent response."""


class RemoteError(BridgeError):
    """The bridge rejected a well-formed request."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True)
class BridgeResponse:
    image: np.ndarray
    metadata: dict[str, Any]


def normalize_action(action: Sequence[int] | np.ndarray) -> np.ndarray:
    values = np.asarray(action, dtype=np.int64)
    if values.shape != (len(CONTROL_FIELDS),):
        raise ValueError(f"action must have shape ({len(CONTROL_FIELDS)},), got {values.shape}")
    if bool(np.any(values < 0)) or bool(np.any(values >= ACTION_NVECS)):
        raise ValueError(f"action components must be within MultiDiscrete({ACTION_NVECS.tolist()})")
    return values


def action_to_wire(action: Sequence[int] | np.ndarray) -> dict[str, int | bool]:
    values = normalize_action(action)
    return {
        "move_x": int(values[0]) - 1,
        "move_y": int(values[1]) - 1,
        "jump": bool(values[2]),
        "dash": bool(values[3]),
        "grab": bool(values[4]),
    }


def action_label(action: Sequence[int] | np.ndarray) -> str:
    wire = action_to_wire(action)
    parts = [f"x={wire['move_x']}", f"y={wire['move_y']}"]
    parts.extend(name for name in ("jump", "dash", "grab") if wire[name])
    return "+".join(parts)


def encode_request(
    request_id: int,
    command: str,
    action: Sequence[int] | np.ndarray | None = None,
    task: Mapping[str, Any] | None = None,
) -> bytes:
    payload: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "request_id": request_id,
        "command": command,
    }
    if action is not None:
        payload["action"] = action_to_wire(action)
    if task is not None:
        payload["task"] = dict(task)
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def decode_response(parts: list[bytes], request_id: int) -> BridgeResponse:
    if len(parts) not in (1, 2):
        raise ProtocolError(f"expected 1 or 2 response frames, got {len(parts)}")
    try:
        metadata = json.loads(parts[0].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError("metadata is not valid UTF-8 JSON") from exc
    if not isinstance(metadata, dict):
        raise ProtocolError("metadata must be a JSON object")
    if metadata.get("protocol_version") != PROTOCOL_VERSION:
        raise ProtocolError("response protocol_version does not match")
    if metadata.get("request_id") != request_id:
        raise ProtocolError("response request_id does not match")
    if metadata.get("ok") is not True:
        error = metadata.get("error", {})
        raise RemoteError(str(error.get("code", "bridge_error")), str(error.get("message", "request failed")))
    if len(parts) != 2:
        raise ProtocolError("successful response is missing its image frame")
    image_spec = metadata.get("image")
    expected_spec = {"width": 64, "height": 64, "channels": 3, "dtype": "uint8"}
    if image_spec != expected_spec:
        raise ProtocolError(f"unexpected image specification: {image_spec!r}")
    if len(parts[1]) != IMAGE_BYTES:
        raise ProtocolError(f"expected {IMAGE_BYTES} image bytes, got {len(parts[1])}")
    if metadata.get("action_space") != ACTION_SPACE_SPEC:
        raise ProtocolError("action-space specification does not match the environment")
    return BridgeResponse(np.frombuffer(parts[1], dtype=np.uint8).reshape(IMAGE_SHAPE).copy(), metadata)


class BridgeClient:
    """Synchronous REQ client with request correlation and state validation."""

    def __init__(
        self,
        endpoint: str = "tcp://127.0.0.1:7777",
        timeout_ms: int = 30_000,
        expected_instance_id: int | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.timeout_ms = timeout_ms
        self._context = zmq.Context()
        self._socket = self._make_socket()
        self._request_id = 0
        self._episode_id: int | None = None
        self._game_frame: int | None = None
        self._instance_id = expected_instance_id

    def _make_socket(self) -> zmq.Socket[bytes]:
        socket = self._context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        socket.connect(self.endpoint)
        return socket

    def _recover_socket(self) -> None:
        self._socket.close(linger=0)
        self._socket = self._make_socket()

    def request(
        self,
        command: str,
        action: Sequence[int] | np.ndarray | None = None,
        task: Mapping[str, Any] | None = None,
    ) -> BridgeResponse:
        self._request_id += 1
        request_id = self._request_id
        try:
            self._socket.send(encode_request(request_id, command, action, task))
            parts = self._socket.recv_multipart()
        except zmq.Again as exc:
            self._recover_socket()
            raise BridgeTimeout(f"bridge timed out after {self.timeout_ms} ms during {command}") from exc
        response = decode_response(parts, request_id)
        self._validate_sequence(command, response.metadata)
        return response

    def _validate_sequence(self, command: str, metadata: dict[str, Any]) -> None:
        instance_id = metadata.get("instance_id")
        if not isinstance(instance_id, int) or instance_id < 0:
            raise ProtocolError("instance_id must be a non-negative integer")
        if self._instance_id is None:
            self._instance_id = instance_id
        elif instance_id != self._instance_id:
            raise ProtocolError(f"response came from instance {instance_id}, expected {self._instance_id}")
        if not isinstance(metadata.get("bridge_port"), int) or not 1 <= metadata["bridge_port"] <= 65535:
            raise ProtocolError("bridge_port must be an integer between 1 and 65535")
        for field in ("episode_id", "decision_step", "game_frame"):
            if not isinstance(metadata.get(field), int) or metadata[field] < 0:
                raise ProtocolError(f"{field} must be a non-negative integer")
        if command == "reset":
            if metadata["decision_step"] != 0:
                raise ProtocolError("reset response decision_step must be zero")
            if self._episode_id is not None and metadata["episode_id"] <= self._episode_id:
                raise ProtocolError("episode_id did not increase after reset")
        else:
            if metadata["episode_id"] != self._episode_id:
                raise ProtocolError("episode_id changed without reset")
            if self._game_frame is not None and metadata["game_frame"] <= self._game_frame:
                raise ProtocolError("game_frame did not increase after step")
        self._episode_id = metadata["episode_id"]
        self._game_frame = metadata["game_frame"]

    def reset(self, task: Mapping[str, Any] | None = None) -> BridgeResponse:
        return self.request("reset", task=task)

    def step(self, action: Sequence[int] | np.ndarray) -> BridgeResponse:
        return self.request("step", action=normalize_action(action))

    def close(self) -> None:
        self._socket.close(linger=0)
        self._context.term()
