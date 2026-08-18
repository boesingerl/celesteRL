"""Gymnasium environment backed by the lockstep Celeste bridge."""

from __future__ import annotations

from collections.abc import Sequence
from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .protocol import ACTION_NVECS, BridgeClient, BridgeResponse, action_to_wire, normalize_action
from .tasks import BENCHMARK_TASK, Task


class CelesteEnv(gym.Env[np.ndarray, np.ndarray]):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 15}

    def __init__(
        self,
        endpoint: str = "tcp://127.0.0.1:7777",
        timeout_ms: int = 30_000,
        render_mode: str | None = None,
        client: BridgeClient | None = None,
        expected_instance_id: int | None = None,
        tasks: Sequence[Task] | None = None,
    ) -> None:
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        self.observation_space = spaces.Box(0, 255, shape=(64, 64, 3), dtype=np.uint8)
        self.action_space = spaces.MultiDiscrete(ACTION_NVECS)
        self.render_mode = render_mode
        self.client = client or BridgeClient(endpoint, timeout_ms, expected_instance_id=expected_instance_id)
        self._owns_client = client is None
        self._tasks: tuple[Task, ...] = ()
        self._weights: np.ndarray | None = None
        self.set_task_pool(tasks or (BENCHMARK_TASK,))
        self._active_task: Task | None = None
        self._steps = 0
        self._checkpoint_index = 0
        self._last_image: np.ndarray | None = None

    @property
    def active_task(self) -> Task | None:
        """The selected task, exposed for observation-only wrappers."""
        return self._active_task

    def set_task_pool(self, tasks: Sequence[Task], weights: Sequence[float] | None = None) -> None:
        values = tuple(tasks)
        if not values:
            raise ValueError("task pool must not be empty")
        normalized: np.ndarray | None = None
        if weights is not None:
            normalized = np.asarray(weights, dtype=np.float64)
            if normalized.shape != (len(values),) or bool(np.any(normalized < 0)) or normalized.sum() <= 0:
                raise ValueError("task weights must be non-negative and match the task pool")
            normalized = normalized / normalized.sum()
        self._tasks = values
        self._weights = normalized

    @staticmethod
    def _info(response: BridgeResponse, *, action: np.ndarray | None = None) -> dict[str, Any]:
        metadata = response.metadata
        info = {key: value for key, value in metadata.items() if key not in {"ok", "image", "reward", "terminated"}}
        if action is not None:
            info["action"] = action_to_wire(action)
        return info

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        requested = None if options is None else options.get("task")
        if requested is not None and not isinstance(requested, Task):
            raise ValueError("reset option 'task' must be a Task")
        if requested is None:
            index = int(self.np_random.choice(len(self._tasks), p=self._weights))
            requested = self._tasks[index]
        self._active_task = requested
        response = self.client.reset(requested.to_wire())
        self._steps = 0
        self._checkpoint_index = 0
        self._last_image = response.image
        info = self._info(response)
        if requested.checkpoints:
            info.update(checkpoint_index=0, checkpoint_count=len(requested.checkpoints), checkpoint_progress=0.0)
        return response.image, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        values = normalize_action(action)
        if not self.action_space.contains(values):
            raise ValueError(f"invalid action {values!r}")
        response = self.client.step(values)
        self._steps += 1
        self._last_image = response.image
        terminated = bool(response.metadata["terminated"])
        assert self._active_task is not None
        truncated = self._steps >= self._active_task.max_episode_steps and not terminated
        info = self._info(response, action=values)
        if truncated:
            info["TimeLimit.truncated"] = True
        reward = float(response.metadata["reward"])
        if self._active_task.checkpoints:
            # Replace Euclidean route shaping from the bridge with ordered,
            # reviewed spatial milestones. Terminal rewards remain identical.
            event = str(response.metadata.get("event", "running"))
            reward = -0.001
            if event == "success":
                reward += 2.0
            elif event in {"death", "off_route"}:
                reward -= 1.0
            debug = response.metadata.get("debug", {})
            if self._checkpoint_index < len(self._active_task.checkpoints):
                checkpoint = self._active_task.checkpoints[self._checkpoint_index]
                x, y = debug.get("x"), debug.get("y")
                if isinstance(x, (int, float)) and isinstance(y, (int, float)) and checkpoint.contains(float(x), float(y)):
                    self._checkpoint_index += 1
                    reward += self._active_task.checkpoint_reward / len(self._active_task.checkpoints)
                    info["checkpoint_reached"] = self._checkpoint_index
            info.update(
                checkpoint_index=self._checkpoint_index,
                checkpoint_count=len(self._active_task.checkpoints),
                checkpoint_progress=self._checkpoint_index / len(self._active_task.checkpoints),
            )
        reward -= 1.0 if truncated else 0.0
        return response.image, reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        return None if self._last_image is None else self._last_image.copy()

    def close(self) -> None:
        if self._owns_client:
            self.client.close()


CelesteImgGym = CelesteEnv


class GoalConditionedCelesteEnv(gym.Wrapper):
    """Add an oracle checkpoint goal and an internal four-frame image stack."""

    GOAL_SCALE = 128.0
    FRAME_STACK = 4

    def __init__(self, env: CelesteEnv, goal_reward_scale: float = 0.0) -> None:
        super().__init__(env)
        if goal_reward_scale < 0:
            raise ValueError("goal_reward_scale must be non-negative")
        self.goal_reward_scale = float(goal_reward_scale)
        image_space = env.observation_space
        height, width, channels = image_space.shape
        self.observation_space = spaces.Dict({
            "image": spaces.Box(
                0,
                255,
                shape=(height, width, channels * self.FRAME_STACK),
                dtype=np.uint8,
            ),
            "goal": spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32),
        })
        self._frames: deque[np.ndarray] = deque(maxlen=self.FRAME_STACK)
        self._goal_index = 0
        self._goal_potential: float | None = None

    @property
    def celeste_env(self) -> CelesteEnv:
        return self.env

    def set_task_pool(self, tasks: Sequence[Task], weights: Sequence[float] | None = None) -> None:
        self.celeste_env.set_task_pool(tasks, weights)

    def _goal(self, info: dict[str, Any]) -> tuple[np.ndarray, float | None]:
        task = self.celeste_env.active_task
        index = int(info.get("checkpoint_index", 0))
        debug = info.get("debug", {})
        x, y = debug.get("x"), debug.get("y")
        if (
            task is None
            or index >= len(task.checkpoints)
            or not isinstance(x, (int, float))
            or not isinstance(y, (int, float))
        ):
            return np.array([0.0, 0.0, 0.0], dtype=np.float32), None
        checkpoint = task.checkpoints[index]
        dx, dy = checkpoint.x - float(x), checkpoint.y - float(y)
        goal = np.array([
            np.clip(dx / self.GOAL_SCALE, -1.0, 1.0),
            np.clip(dy / self.GOAL_SCALE, -1.0, 1.0),
            1.0,
        ], dtype=np.float32)
        return goal, float(np.hypot(dx, dy))

    @classmethod
    def _potential(cls, checkpoint: Any, info: dict[str, Any]) -> float | None:
        """Negative normalized distance to the checkpoint rectangle."""
        debug = info.get("debug", {})
        x, y = debug.get("x"), debug.get("y")
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            return None
        dx = max(abs(float(x) - checkpoint.x) - checkpoint.half_width, 0.0)
        dy = max(abs(float(y) - checkpoint.y) - checkpoint.half_height, 0.0)
        return -float(np.hypot(dx, dy)) / cls.GOAL_SCALE

    def _current_potential(self, info: dict[str, Any]) -> float | None:
        task = self.celeste_env.active_task
        index = int(info.get("checkpoint_index", 0))
        if task is None or index >= len(task.checkpoints):
            return None
        return self._potential(task.checkpoints[index], info)

    def _observation(self, image: np.ndarray, info: dict[str, Any], *, reset: bool) -> dict[str, np.ndarray]:
        if reset:
            self._frames.clear()
            self._frames.extend(image.copy() for _ in range(self.FRAME_STACK))
        else:
            self._frames.append(image.copy())
        goal, distance = self._goal(info)
        info["goal_valid"] = bool(goal[2])
        if distance is not None:
            info["goal_distance"] = distance
        return {"image": np.concatenate(tuple(self._frames), axis=-1), "goal": goal}

    def reset(self, **kwargs: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        image, info = self.celeste_env.reset(**kwargs)
        self._goal_index = int(info.get("checkpoint_index", 0))
        self._goal_potential = self._current_potential(info)
        return self._observation(image, info, reset=True), info

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        previous_potential = self._goal_potential
        previous_index = self._goal_index
        image, reward, terminated, truncated, info = self.celeste_env.step(action)
        task = self.celeste_env.active_task
        current_index = int(info.get("checkpoint_index", previous_index))
        shaping_reward = 0.0
        if (
            self.goal_reward_scale
            and previous_potential is not None
            and task is not None
            and previous_index < len(task.checkpoints)
        ):
            # Evaluate the transition against the old goal. Reaching a checkpoint
            # therefore ends at potential zero instead of creating a distance jump
            # to the next checkpoint in the same reward.
            next_potential = self._potential(task.checkpoints[previous_index], info)
            if next_potential is not None:
                shaping_reward = self.goal_reward_scale * (next_potential - previous_potential)
                reward += shaping_reward
        self._goal_index = current_index
        self._goal_potential = self._current_potential(info)
        info["goal_shaping_reward"] = shaping_reward
        info["task_reward"] = reward - shaping_reward
        return self._observation(image, info, reset=False), reward, terminated, truncated, info
