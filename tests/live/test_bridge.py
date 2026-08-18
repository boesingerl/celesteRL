"""Opt-in checks against a running Celeste process."""

import os

import numpy as np
import pytest

from celeste_rl.env import CelesteEnv, GoalConditionedCelesteEnv
from celeste_rl.protocol import BridgeClient
from celeste_rl.tasks import BENCHMARK_TASK, Task, forsaken_manifest

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("CELESTE_RL_LIVE") != "1", reason="set CELESTE_RL_LIVE=1"),
]


def test_repeatable_reset_and_directions() -> None:
    client = BridgeClient()
    try:
        first = client.reset(BENCHMARK_TASK.to_wire())
        second = client.reset(BENCHMARK_TASK.to_wire())
        assert first.metadata["debug"]["room"] == "jump_start"
        assert first.metadata["debug"]["controls_released"]
        assert first.metadata["debug"]["on_ground"]
        assert first.metadata["debug"]["observation_world_size"] == 256
        assert first.metadata["debug"]["grab_mode"] == "Hold"
        assert first.metadata["reward"] == 0
        assert first.metadata["decision_step"] == 0
        assert first.metadata["game_frame"] == 0
        assert first.metadata["debug"]["x"] == second.metadata["debug"]["x"]
        assert first.metadata["debug"]["y"] == second.metadata["debug"]["y"]
        np.testing.assert_array_equal(first.image, second.image)

        spawn_x = second.metadata["debug"]["x"]
        neutral = client.step([1, 1, 0, 0, 0])
        assert neutral.metadata["game_frame"] == 4
        assert neutral.metadata["action_repeat"] == 4
        assert neutral.metadata["debug"]["x"] == pytest.approx(spawn_x, abs=0.01)
        assert client.step([2, 1, 0, 0, 0]).metadata["debug"]["x"] > spawn_x

        left_spawn = client.reset(BENCHMARK_TASK.to_wire()).metadata["debug"]["x"]
        for _ in range(5):
            left = client.step([0, 1, 0, 0, 0])
        assert left.metadata["debug"]["x"] < left_spawn
    finally:
        client.close()


def test_right_only_is_blocked_and_scripted_jumps_succeed() -> None:
    client = BridgeClient()
    try:
        client.reset(BENCHMARK_TASK.to_wire())
        for _ in range(50):
            blocked = client.step([2, 1, 0, 0, 0])
        assert blocked.metadata["debug"]["x"] < 112

        result = client.reset(BENCHMARK_TASK.to_wire())
        for _ in range(250):
            debug = result.metadata["debug"]
            x = debug["x"]
            # Hold jump for multiple decisions so Celeste applies its normal
            # variable-height jump, then release after clearing each obstacle.
            approaching_obstacle = 75 <= x < 120 or 175 <= x < 235
            action = [2, 1, int(approaching_obstacle), 0, 0]
            result = client.step(action)
            if result.metadata["terminated"]:
                break
        assert result.metadata["event"] == "success"
        assert result.metadata["action_repeat"] <= 4
        assert result.metadata["reward"] > 1.0
    finally:
        client.close()


def test_dash_grab_and_forsaken_reset() -> None:
    client = BridgeClient()
    task = forsaken_manifest().room_tasks()[0]
    try:
        reset = client.reset(task.to_wire())
        assert reset.metadata["task_id"] == task.id
        assert reset.metadata["debug"]["room"] == "1"
        assert reset.metadata["debug"]["grab_mode"] == "Hold"
        dashed = client.step([2, 1, 0, 1, 0])
        assert dashed.metadata["game_frame"] == 4
        assert dashed.metadata["debug"]["dashes"] < reset.metadata["debug"]["dashes"]
        held = client.step([2, 0, 1, 0, 1])
        assert held.metadata["debug"]["grab_mode"] == "Hold"
    finally:
        client.close()


def test_goal_conditioned_forsaken_reset_points_to_first_checkpoint() -> None:
    task = forsaken_manifest().room_tasks()[1]
    env = GoalConditionedCelesteEnv(CelesteEnv(tasks=(task,)))
    try:
        observation, info = env.reset()
        checkpoint = task.checkpoints[0]
        debug = info["debug"]
        expected = np.array([
            np.clip((checkpoint.x - debug["x"]) / env.GOAL_SCALE, -1, 1),
            np.clip((checkpoint.y - debug["y"]) / env.GOAL_SCALE, -1, 1),
            1,
        ], dtype=np.float32)
        np.testing.assert_allclose(observation["goal"], expected)
        assert observation["image"].shape == (64, 64, 12)
        assert info["goal_valid"]
    finally:
        env.close()


def test_time_limit_is_followed_by_full_reload() -> None:
    short = Task("benchmark-time-limit", BENCHMARK_TASK.area_sid, BENCHMARK_TASK.route, max_episode_steps=250)
    env = CelesteEnv(tasks=(short,))
    try:
        initial, initial_info = env.reset()
        for decision in range(250):
            _, _, terminated, truncated, info = env.step(np.array([1, 1, 0, 0, 0]))
            assert not terminated
            assert truncated == (decision == 249)
        assert info["TimeLimit.truncated"]
        reset_image, reset_info = env.reset()
        assert reset_info["decision_step"] == 0
        assert reset_info["game_frame"] == 0
        assert reset_info["debug"]["x"] == initial_info["debug"]["x"]
        np.testing.assert_array_equal(reset_image, initial)
    finally:
        env.close()
