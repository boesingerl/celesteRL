"""Benchmark-specific TensorBoard metrics."""

from __future__ import annotations

import json
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

from stable_baselines3.common.callbacks import BaseCallback

from .tasks import Task


class BenchmarkMetricsCallback(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.started = time.monotonic()
        self.actions: Counter[str] = Counter()
        self.game_frames = 0
        self.resets = 0
        self.per_instance: dict[int, Counter[str]] = {}
        self.collection_seconds = 0.0
        self._rollout_started: float | None = None

    def _on_rollout_start(self) -> None:
        self._rollout_started = time.monotonic()

    def _on_rollout_end(self) -> None:
        if self._rollout_started is not None:
            self.collection_seconds += time.monotonic() - self._rollout_started
            self._rollout_started = None

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            instance_id = int(info.get("instance_id", -1))
            instance = self.per_instance.setdefault(instance_id, Counter())
            action = info.get("action")
            if isinstance(action, dict):
                for name, value in action.items():
                    key = f"{name}_{str(value).lower()}"
                    self.actions[key] += 1
                    instance[f"action_{key}"] += 1
            advanced_frames = int(info.get("action_repeat", 0)) + int(info.get("settle_frames", 0))
            self.game_frames += advanced_frames
            instance["decisions"] += 1
            instance["game_frames"] += advanced_frames
            if info.get("decision_step") == 0:
                self.resets += 1
            if info.get("event") in {"success", "death"} or info.get("TimeLimit.truncated"):
                self.resets += 1
            episode = info.get("episode")
            if episode:
                self.logger.record("benchmark/episode_reward", episode["r"])
                self.logger.record("benchmark/episode_length", episode["l"])
            if info.get("event") in {"success", "death"}:
                self.logger.record("benchmark/success", float(info["event"] == "success"))
                instance[info["event"]] += 1
            if "checkpoint_progress" in info:
                self.logger.record("benchmark/checkpoint_progress", float(info["checkpoint_progress"]))
            if "checkpoint_reached" in info:
                instance["checkpoints"] += 1
            if info.get("goal_valid") and "goal_distance" in info:
                self.logger.record("controller/goal_distance", float(info["goal_distance"]))
            if "goal_shaping_reward" in info:
                self.logger.record_mean(
                    "controller/goal_shaping_reward",
                    float(info["goal_shaping_reward"]),
                )
            if "task_reward" in info:
                self.logger.record_mean("controller/task_reward", float(info["task_reward"]))

        if self.n_calls % 100 == 0:
            for component in ("move_x", "move_y", "jump", "dash", "grab"):
                component_counts = {
                    action: count for action, count in self.actions.items()
                    if action.startswith(f"{component}_")
                }
                total = sum(component_counts.values()) or 1
                for action, count in component_counts.items():
                    self.logger.record(f"benchmark/action_{action}", count / total)
            elapsed = max(time.monotonic() - self.started, 1e-6)
            self.logger.record("benchmark/decisions_per_second", self.num_timesteps / elapsed)
            self.logger.record("benchmark/game_frames", self.game_frames)
            self.logger.record("benchmark/resets", self.resets)
        return True

    def summary(self, total_seconds: float | None = None) -> dict[str, Any]:
        elapsed = total_seconds if total_seconds is not None else time.monotonic() - self.started
        return {
            "decisions": self.num_timesteps,
            "decisions_per_second": self.num_timesteps / max(elapsed, 1e-9),
            "collection_seconds": self.collection_seconds,
            "update_and_overhead_seconds": max(0.0, elapsed - self.collection_seconds),
            "game_frames": self.game_frames,
            "resets": self.resets,
            "action_counts": dict(self.actions),
            "per_instance": {str(key): dict(value) for key, value in sorted(self.per_instance.items())},
        }


class RoomCurriculumCallback(BaseCallback):
    """Unlock ordered room tasks and persist the curriculum frontier."""

    def __init__(
        self,
        tasks: tuple[Task, ...],
        state_path: Path,
        checkpoint_path: Path,
        *,
        min_episodes: int = 100,
        success_threshold: float = 0.8,
        consolidation_decisions: int = 100_000,
    ) -> None:
        super().__init__()
        if not tasks:
            raise ValueError("curriculum needs at least one task")
        self.tasks = tasks
        self.state_path = state_path
        self.checkpoint_path = checkpoint_path
        self.min_episodes = min_episodes
        self.success_threshold = success_threshold
        self.consolidation_decisions = consolidation_decisions
        self.frontier = 0
        self.history: deque[bool] = deque(maxlen=min_episodes)
        self.consolidation_started_at: int | None = None

    def _on_training_start(self) -> None:
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.frontier = min(int(state.get("frontier", 0)), len(self.tasks) - 1)
            self.history.extend(bool(value) for value in state.get("frontier_history", []))
            value = state.get("consolidation_started_at")
            self.consolidation_started_at = None if value is None else int(value)
        self._apply_pool()
        self._save_state()

    def _apply_pool(self) -> None:
        unlocked = self.tasks[: self.frontier + 1]
        if self.consolidation_started_at is not None:
            weights = [1.0 / len(unlocked)] * len(unlocked)
        elif len(unlocked) == 1:
            weights = [1.0]
        else:
            weights = [0.5 / (len(unlocked) - 1)] * (len(unlocked) - 1) + [0.5]
        self.training_env.env_method("set_task_pool", unlocked, weights)

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "frontier": self.frontier,
            "frontier_task": self.tasks[self.frontier].id,
            "frontier_history": list(self.history),
            "consolidation_started_at": self.consolidation_started_at,
            "num_timesteps": self.num_timesteps,
        }
        self.state_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def _on_step(self) -> bool:
        changed = False
        for info in self.locals.get("infos", []):
            if info.get("task_id") != self.tasks[self.frontier].id:
                continue
            if info.get("event") in {"success", "death", "off_route"} or info.get("TimeLimit.truncated"):
                self.history.append(info.get("event") == "success")
        if len(self.history) == self.min_episodes:
            rate = sum(self.history) / len(self.history)
            self.logger.record("curriculum/frontier", self.frontier)
            self.logger.record("curriculum/frontier_success_rate", rate)
            if rate >= self.success_threshold:
                self.checkpoint_path.mkdir(parents=True, exist_ok=True)
                self.model.save(self.checkpoint_path / f"unlock-{self.frontier:02d}-{self.tasks[self.frontier].id}")
                if self.frontier + 1 < len(self.tasks):
                    self.frontier += 1
                    self.history.clear()
                    self._apply_pool()
                elif self.consolidation_started_at is None:
                    self.consolidation_started_at = self.num_timesteps
                    self._apply_pool()
                changed = True
        if changed or self.n_calls % 100 == 0:
            self._save_state()
        return self.consolidation_started_at is None or (
            self.num_timesteps - self.consolidation_started_at < self.consolidation_decisions
        )


class TransitionCheckpointCallback(BaseCallback):
    """Save at transition thresholds, independent of the number of environments."""

    def __init__(self, save_every: int, save_path: Path, name_prefix: str) -> None:
        super().__init__()
        self.save_every = save_every
        self.save_path = save_path
        self.name_prefix = name_prefix
        self.next_threshold = save_every

    def _on_training_start(self) -> None:
        self.save_path.mkdir(parents=True, exist_ok=True)
        self.next_threshold = (self.num_timesteps // self.save_every + 1) * self.save_every

    def _on_step(self) -> bool:
        while self.num_timesteps >= self.next_threshold:
            self.model.save(self.save_path / f"{self.name_prefix}_{self.num_timesteps}_steps")
            self.next_threshold += self.save_every
        return True


class DecisionBudgetCallback(BaseCallback):
    def __init__(self, decision_budget: int) -> None:
        super().__init__()
        self.decision_budget = decision_budget

    def _on_step(self) -> bool:
        return self.num_timesteps < self.decision_budget
