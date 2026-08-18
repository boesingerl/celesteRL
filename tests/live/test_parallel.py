"""Opt-in invariants for a concurrently running bridge cluster."""

import os

import numpy as np
import pytest

from celeste_rl.protocol import BridgeClient
from celeste_rl.tasks import BENCHMARK_TASK

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("CELESTE_RL_LIVE") != "1", reason="set CELESTE_RL_LIVE=1"),
]


def test_parallel_resets_and_steps_are_identical() -> None:
    instances = int(os.environ.get("CELESTE_RL_INSTANCES", "1"))
    clients = [
        BridgeClient(f"tcp://127.0.0.1:{7777 + index}", expected_instance_id=index)
        for index in range(instances)
    ]
    try:
        resets = [client.reset(BENCHMARK_TASK.to_wire()) for client in clients]
        reference = resets[0]
        for index, response in enumerate(resets):
            assert response.metadata["instance_id"] == index
            assert response.metadata["bridge_port"] == 7777 + index
            assert response.metadata["debug"] == reference.metadata["debug"]
            np.testing.assert_array_equal(response.image, reference.image)
        steps = [client.step([2, 1, 0, 0, 0]) for client in clients]
        for response in steps:
            assert response.metadata["game_frame"] == 4
            assert response.metadata["action_repeat"] == 4
            assert response.metadata["debug"] == steps[0].metadata["debug"]
            np.testing.assert_array_equal(response.image, steps[0].image)
    finally:
        for client in clients:
            client.close()
