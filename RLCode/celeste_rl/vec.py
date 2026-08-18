"""Stable-Baselines3 vector wrappers used by training and evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack, VecTransposeImage
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from .env import CelesteEnv, GoalConditionedCelesteEnv
from .tasks import Task

COMBINED_ROLLOUT_SIZE = 512


class RepeatInitialVecFrameStack(VecFrameStack):
    """Frame stack whose reset padding repeats the first observation."""

    def reset(self) -> np.ndarray:
        observation = super().reset()
        channels = observation.shape[1] // self.stacked_obs.n_stack
        latest = observation[:, -channels:, ...].copy()
        for offset in range(0, observation.shape[1], channels):
            observation[:, offset : offset + channels, ...] = latest
        self.stacked_obs.stacked_obs[...] = observation
        return observation


def endpoints_from_count(instances: int, base_port: int = 7777) -> list[str]:
    if instances < 1:
        raise ValueError("instances must be positive")
    if not 1 <= base_port <= 65535 or base_port + instances - 1 > 65535:
        raise ValueError("generated bridge ports must be between 1 and 65535")
    return [f"tcp://127.0.0.1:{base_port + index}" for index in range(instances)]


def rollout_steps(instances: int, combined_rollout_size: int = COMBINED_ROLLOUT_SIZE) -> int:
    if instances < 1 or combined_rollout_size % instances:
        raise ValueError("instance count must evenly divide the combined rollout size")
    return combined_rollout_size // instances


def _new_env(
    endpoint: str,
    timeout_ms: int,
    instance_id: int | None,
    tasks: Sequence[Task] | None,
    goal_conditioned: bool,
    goal_reward_scale: float,
) -> CelesteEnv | GoalConditionedCelesteEnv:
    env = CelesteEnv(endpoint, timeout_ms, expected_instance_id=instance_id, tasks=tasks)
    return GoalConditionedCelesteEnv(env, goal_reward_scale) if goal_conditioned else env


def make_vec_env(
    endpoints: str | Sequence[str],
    timeout_ms: int = 30_000,
    tasks: Sequence[Task] | None = None,
    *,
    goal_conditioned: bool = False,
    goal_reward_scale: float = 0.0,
) -> VecEnv:
    endpoint_list = [endpoints] if isinstance(endpoints, str) else list(endpoints)
    if not endpoint_list:
        raise ValueError("at least one endpoint is required")
    factories = [
        partial(
            _new_env,
            endpoint,
            timeout_ms,
            index if len(endpoint_list) > 1 else None,
            tasks,
            goal_conditioned,
            goal_reward_scale,
        )
        for index, endpoint in enumerate(endpoint_list)
    ]
    vec: VecEnv
    if len(factories) == 1:
        vec = DummyVecEnv(factories)
    else:
        vec = SubprocVecEnv(factories, start_method="spawn")
    vec = VecTransposeImage(vec)
    if goal_conditioned:
        return vec
    return RepeatInitialVecFrameStack(vec, n_stack=4, channels_order="first")
