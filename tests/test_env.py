from typing import Any

import numpy as np
from gymnasium.utils.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage

from celeste_rl.env import CelesteEnv, GoalConditionedCelesteEnv
from celeste_rl.protocol import ACTION_SPACE_SPEC, BridgeResponse
from celeste_rl.tasks import BENCHMARK_TASK, Checkpoint, Task
from celeste_rl.vec import RepeatInitialVecFrameStack


class FakeBridge:
    def __init__(self) -> None:
        self.episode = 0; self.step_count = 0; self.frame = 0
        self.actions: list[np.ndarray] = []

    def response(self, event: str, reward: float = 0.0, terminated: bool = False) -> BridgeResponse:
        image = np.full((64, 64, 3), (self.frame + 1) % 256, dtype=np.uint8)
        metadata: dict[str, Any] = {
            "ok": True, "protocol_version": 2, "request_id": 1,
            "episode_id": self.episode, "decision_step": self.step_count,
            "game_frame": self.frame, "action_repeat": 4 if self.step_count else 0,
            "reward": reward, "terminated": terminated, "event": event,
            "image": {"width": 64, "height": 64, "channels": 3, "dtype": "uint8"},
            "action_space": ACTION_SPACE_SPEC, "task_id": "jump-benchmark",
            "debug": {"x": float(self.step_count), "y": 0.0, "room": "jump_start", "controllable": True},
        }
        return BridgeResponse(image, metadata)

    def reset(self, task: dict | None = None) -> BridgeResponse:
        self.episode = 1; self.step_count = self.frame = 0
        return self.response("reset")

    def step(self, action: np.ndarray) -> BridgeResponse:
        self.actions.append(np.asarray(action)); self.step_count += 1; self.frame += 4
        return self.response("running", reward=0.01)


def test_gymnasium_api_compliance() -> None:
    check_env(CelesteEnv(client=FakeBridge()), skip_render_check=False)


def test_action_mapping_and_time_limit() -> None:
    bridge = FakeBridge()
    short = Task("short", BENCHMARK_TASK.area_sid, BENCHMARK_TASK.route, max_episode_steps=2)
    env = CelesteEnv(client=bridge, tasks=(short,))
    observation, info = env.reset()
    assert observation.shape == (64, 64, 3)
    assert info["debug"]["room"] == "jump_start"
    right = np.array([2, 1, 0, 0, 0])
    _, reward, terminated, truncated, info = env.step(right)
    assert (reward, terminated, truncated) == (0.01, False, False)
    assert info["action"] == {"move_x": 1, "move_y": 0, "jump": False, "dash": False, "grab": False}
    _, timeout_reward, _, truncated, info = env.step(np.array([0, 1, 0, 0, 0]))
    assert truncated and info["TimeLimit.truncated"]
    assert timeout_reward == -0.99
    np.testing.assert_array_equal(bridge.actions[0], right)


def test_frame_stack_repeats_initial_observation() -> None:
    bridge = FakeBridge()
    vec = RepeatInitialVecFrameStack(
        VecTransposeImage(DummyVecEnv([lambda: CelesteEnv(client=bridge)])),
        n_stack=4, channels_order="first",
    )
    observation = vec.reset()
    assert observation.shape == (1, 12, 64, 64)
    for offset in (0, 3, 6):
        np.testing.assert_array_equal(observation[:, offset : offset + 3], observation[:, 9:12])
    vec.close()


def test_ordered_checkpoint_reward_replaces_distance_shaping() -> None:
    bridge = FakeBridge()
    shaped = Task(
        "shaped",
        BENCHMARK_TASK.area_sid,
        BENCHMARK_TASK.route,
        checkpoints=(Checkpoint(1, 0, 0.25, 0.25), Checkpoint(2, 0, 0.25, 0.25)),
        checkpoint_reward=4.0,
    )
    env = CelesteEnv(client=bridge, tasks=(shaped,))
    _, info = env.reset()
    assert info["checkpoint_progress"] == 0.0
    _, first_reward, _, _, info = env.step(np.array([1, 1, 0, 0, 0]))
    assert first_reward == 1.999
    assert info["checkpoint_reached"] == 1
    _, second_reward, _, _, info = env.step(np.array([1, 1, 0, 0, 0]))
    assert second_reward == 1.999
    assert info["checkpoint_progress"] == 1.0


def test_goal_conditioned_observation_tracks_next_checkpoint_without_changing_reward() -> None:
    bridge = FakeBridge()
    task = Task(
        "goal-conditioned",
        BENCHMARK_TASK.area_sid,
        BENCHMARK_TASK.route,
        checkpoints=(Checkpoint(1, 0, 0.25, 0.25), Checkpoint(2, 0, 0.25, 0.25)),
        checkpoint_reward=4.0,
    )
    env = GoalConditionedCelesteEnv(CelesteEnv(client=bridge, tasks=(task,)))
    observation, info = env.reset()
    assert observation["image"].shape == (64, 64, 12)
    for offset in (0, 3, 6):
        np.testing.assert_array_equal(
            observation["image"][..., offset : offset + 3], observation["image"][..., 9:12]
        )
    np.testing.assert_allclose(observation["goal"], [1 / 128, 0, 1])
    assert info["goal_valid"] and info["goal_distance"] == 1.0

    observation, reward, _, _, info = env.step(np.array([1, 1, 0, 0, 0]))
    assert reward == 1.999
    assert info["checkpoint_reached"] == 1
    np.testing.assert_allclose(observation["goal"], [1 / 128, 0, 1])

    observation, reward, _, _, info = env.step(np.array([1, 1, 0, 0, 0]))
    assert reward == 1.999
    np.testing.assert_array_equal(observation["goal"], [0, 0, 0])
    assert not info["goal_valid"] and "goal_distance" not in info


def test_goal_reward_adds_progress_without_goal_switch_jump() -> None:
    bridge = FakeBridge()
    task = Task(
        "goal-reward",
        BENCHMARK_TASK.area_sid,
        BENCHMARK_TASK.route,
        checkpoints=(Checkpoint(4, 0, 0.25, 0.25), Checkpoint(8, 0, 0.25, 0.25)),
        checkpoint_reward=4.0,
    )
    env = GoalConditionedCelesteEnv(CelesteEnv(client=bridge, tasks=(task,)), goal_reward_scale=1.0)
    env.reset()

    _, reward, _, _, info = env.step(np.array([1, 1, 0, 0, 0]))
    assert np.isclose(info["goal_shaping_reward"], 1 / 128)
    assert np.isclose(info["task_reward"], -0.001)
    assert np.isclose(reward, -0.001 + 1 / 128)

    # Entering the first region evaluates distance to that old region (zero),
    # rather than applying the much larger distance to the newly selected goal.
    bridge.step_count = 3
    _, reward, _, _, info = env.step(np.array([1, 1, 0, 0, 0]))
    assert info["checkpoint_reached"] == 1
    assert np.isclose(info["goal_shaping_reward"], 2.75 / 128)
    assert np.isclose(info["task_reward"], 1.999)
    assert np.isclose(reward, 1.999 + 2.75 / 128)


def test_goal_conditioned_vec_transposes_only_the_stacked_image() -> None:
    bridge = FakeBridge()
    task = Task(
        "goal-conditioned",
        BENCHMARK_TASK.area_sid,
        BENCHMARK_TASK.route,
        checkpoints=(Checkpoint(256, -256),),
    )
    vec = VecTransposeImage(DummyVecEnv([
        lambda: GoalConditionedCelesteEnv(CelesteEnv(client=bridge, tasks=(task,)))
    ]))
    observation = vec.reset()
    assert observation["image"].shape == (1, 12, 64, 64)
    assert observation["goal"].shape == (1, 3)
    np.testing.assert_array_equal(observation["goal"][0], [1, -1, 1])
    vec.close()
