"""Deterministic and random evaluation for fixed Celeste tasks."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO

from .protocol import ACTION_NVECS, action_to_wire
from .tasks import BENCHMARK_TASK, Task
from .vec import make_vec_env


def _action_batch(value: np.ndarray, count: int) -> np.ndarray:
    actions = np.asarray(value, dtype=np.int64)
    if actions.shape == (len(ACTION_NVECS),) and count == 1:
        actions = actions.reshape(1, -1)
    if actions.shape != (count, len(ACTION_NVECS)):
        raise ValueError(f"action function returned shape {actions.shape}, expected {(count, len(ACTION_NVECS))}")
    return actions


def _record_action(counter: Counter[str], action: np.ndarray) -> None:
    wire = action_to_wire(action)
    counter[f"move_x_{wire['move_x']}"] += 1
    counter[f"move_y_{wire['move_y']}"] += 1
    for field in ("jump", "dash", "grab"):
        counter[f"{field}_{str(wire[field]).lower()}"] += 1


def evaluate_policy(
    action_fn: Callable[[Any], np.ndarray],
    endpoints: str | Sequence[str],
    episodes: int = 100,
    task: Task = BENCHMARK_TASK,
    *,
    goal_conditioned: bool = False,
) -> dict[str, Any]:
    if episodes < 1:
        raise ValueError("episodes must be positive")
    env = make_vec_env(endpoints, tasks=(task,), goal_conditioned=goal_conditioned)
    num_envs = env.num_envs
    targets = np.full(num_envs, episodes // num_envs, dtype=np.int64)
    targets[: episodes % num_envs] += 1
    completed = np.zeros(num_envs, dtype=np.int64)
    running_rewards = np.zeros(num_envs, dtype=np.float64)
    running_lengths = np.zeros(num_envs, dtype=np.int64)
    rewards: list[float] = []
    lengths: list[int] = []
    actions: Counter[str] = Counter()
    successes = 0
    per_instance = {str(index): Counter() for index in range(num_envs)}
    running_checkpoint_progress = np.zeros(num_envs, dtype=np.float64)
    checkpoint_progress: list[float] = []
    running_checkpoint_index = np.zeros(num_envs, dtype=np.int64)
    furthest_checkpoints: list[int] = []
    try:
        observation = env.reset()
        while int(completed.sum()) < episodes:
            action_batch = _action_batch(action_fn(observation), num_envs)
            observation, reward, done, infos = env.step(action_batch)
            for index in range(num_envs):
                if completed[index] >= targets[index]:
                    continue
                _record_action(actions, action_batch[index])
                running_rewards[index] += float(reward[index])
                running_lengths[index] += 1
                running_checkpoint_progress[index] = max(
                    running_checkpoint_progress[index], float(infos[index].get("checkpoint_progress", 0.0))
                )
                running_checkpoint_index[index] = max(
                    running_checkpoint_index[index], int(infos[index].get("checkpoint_index", 0))
                )
                if bool(done[index]):
                    success = infos[index].get("event") == "success"
                    successes += int(success)
                    rewards.append(float(running_rewards[index]))
                    lengths.append(int(running_lengths[index]))
                    checkpoint_progress.append(float(running_checkpoint_progress[index]))
                    furthest_checkpoints.append(int(running_checkpoint_index[index]))
                    running_rewards[index] = 0.0
                    running_lengths[index] = 0
                    running_checkpoint_progress[index] = 0.0
                    running_checkpoint_index[index] = 0
                    completed[index] += 1
                    per_instance[str(index)]["episodes"] += 1
                    per_instance[str(index)]["successes"] += int(success)
    finally:
        env.close()
    return {
        "task_id": task.id,
        "episodes": episodes,
        "instances": num_envs,
        "successes": successes,
        "success_rate": successes / episodes,
        "mean_reward": float(np.mean(rewards)),
        "mean_episode_length": float(np.mean(lengths)),
        "mean_checkpoint_progress": float(np.mean(checkpoint_progress)) if checkpoint_progress else 0.0,
        "mean_furthest_checkpoint": float(np.mean(furthest_checkpoints)) if furthest_checkpoints else 0.0,
        "furthest_checkpoint_counts": dict(Counter(map(str, furthest_checkpoints))),
        "action_counts": dict(actions),
        "per_instance": {key: dict(value) for key, value in per_instance.items()},
    }


def evaluate_model(
    model_path: Path,
    endpoints: str | Sequence[str],
    episodes: int = 100,
    tasks: Sequence[Task] = (BENCHMARK_TASK,),
) -> dict[str, Any]:
    model = PPO.load(model_path)
    goal_conditioned = isinstance(model.observation_space, spaces.Dict)

    def deterministic(observation: Any) -> np.ndarray:
        action, _ = model.predict(observation, deterministic=True)
        return np.asarray(action)

    if goal_conditioned and any(not task.checkpoints for task in tasks):
        raise ValueError("goal-conditioned models can only be evaluated on tasks with reviewed checkpoints")
    results = [
        evaluate_policy(
            deterministic,
            endpoints,
            episodes,
            task,
            goal_conditioned=goal_conditioned,
        )
        for task in tasks
    ]
    return {
        "tasks": results,
        "goal_conditioned": goal_conditioned,
        "all_tasks_pass_90": all(result["success_rate"] >= 0.9 for result in results),
    }


def write_results(results: dict[str, Any], output: Path | None) -> None:
    rendered = json.dumps(results, indent=2, sort_keys=True)
    print(rendered)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
