import json

import numpy as np
import pytest

from celeste_rl.protocol import (
    ACTION_SPACE_SPEC,
    IMAGE_BYTES,
    BridgeClient,
    BridgeTimeout,
    ProtocolError,
    RemoteError,
    action_to_wire,
    decode_response,
    encode_request,
)


def metadata(request_id: int = 4) -> dict:
    return {
        "ok": True, "protocol_version": 2, "request_id": request_id,
        "instance_id": 0, "bridge_port": 7777, "episode_id": 1,
        "decision_step": 0, "game_frame": 0, "action_repeat": 0,
        "reward": 0.0, "terminated": False, "event": "reset",
        "image": {"width": 64, "height": 64, "channels": 3, "dtype": "uint8"},
        "action_space": ACTION_SPACE_SPEC,
    }


def frames(value: dict | None = None, image: bytes | None = None) -> list[bytes]:
    return [json.dumps(value or metadata()).encode(), image if image is not None else bytes(IMAGE_BYTES)]


def test_request_serialization_and_action_mapping() -> None:
    action = np.array([2, 0, 1, 1, 1])
    assert json.loads(encode_request(9, "step", action)) == {
        "protocol_version": 2, "request_id": 9, "command": "step",
        "action": {"move_x": 1, "move_y": -1, "jump": True, "dash": True, "grab": True},
    }
    assert action_to_wire([0, 1, 0, 0, 0])["move_x"] == -1
    with pytest.raises(ValueError):
        action_to_wire([3, 1, 0, 0, 0])


@pytest.mark.parametrize("parts", [[], [b"not-json"], [b"{}", b"", b"extra"]])
def test_malformed_response(parts: list[bytes]) -> None:
    with pytest.raises(ProtocolError):
        decode_response(parts, 4)


def test_exact_image_length_is_required() -> None:
    with pytest.raises(ProtocolError, match="image bytes"):
        decode_response(frames(image=bytes(IMAGE_BYTES - 1)), 4)


def test_request_id_and_action_space_are_required() -> None:
    wrong_id = metadata(request_id=3)
    with pytest.raises(ProtocolError, match="request_id"):
        decode_response(frames(wrong_id), 4)
    wrong_space = metadata()
    wrong_space["action_space"] = {"type": "discrete"}
    with pytest.raises(ProtocolError, match="action-space"):
        decode_response(frames(wrong_space), 4)


def test_structured_remote_error() -> None:
    error = {"ok": False, "protocol_version": 2, "request_id": 4,
             "error": {"code": "invalid_action", "message": "bad"}}
    with pytest.raises(RemoteError, match="invalid_action"):
        decode_response([json.dumps(error).encode()], 4)


def test_socket_timeout() -> None:
    client = BridgeClient("tcp://127.0.0.1:47653", timeout_ms=20)
    try:
        with pytest.raises(BridgeTimeout):
            client.reset()
    finally:
        client.close()


def test_decoded_image_is_rgb_uint8() -> None:
    response = decode_response(frames(image=bytes([7]) * IMAGE_BYTES), 4)
    assert response.image.shape == (64, 64, 3)
    assert response.image.dtype == np.uint8
    assert response.image.flags.owndata


def test_client_rejects_wrong_instance_and_invalid_port() -> None:
    client = BridgeClient(expected_instance_id=2)
    try:
        with pytest.raises(ProtocolError, match="expected 2"):
            client._validate_sequence("reset", metadata())
        invalid = metadata(); invalid["instance_id"] = 2; invalid["bridge_port"] = 0
        with pytest.raises(ProtocolError, match="bridge_port"):
            client._validate_sequence("reset", invalid)
    finally:
        client.close()
