"""Task manifests and curriculum-ready route definitions."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

BENCHMARK_AREA: Final = "boesingerl/celesteRL/Benchmark"
FORSAKEN_AREA: Final = "Celeste/1-ForsakenCity"


@dataclass(frozen=True)
class Checkpoint:
    x: float
    y: float
    half_width: float = 16.0
    half_height: float = 16.0

    def __post_init__(self) -> None:
        if self.half_width <= 0 or self.half_height <= 0:
            raise ValueError("checkpoint half extents must be positive")

    def contains(self, x: float, y: float) -> bool:
        return abs(x - self.x) <= self.half_width and abs(y - self.y) <= self.half_height


@dataclass(frozen=True)
class Task:
    id: str
    area_sid: str
    route: tuple[str, ...]
    entry_room: str | None = None
    max_episode_steps: int = 400
    checkpoints: tuple[Checkpoint, ...] = ()
    checkpoint_reward: float = 5.0

    def __post_init__(self) -> None:
        if not self.id or not self.area_sid:
            raise ValueError("task id and area_sid must be non-empty")
        if len(self.route) < 2 or any(not room for room in self.route):
            raise ValueError("task route must contain at least two named rooms")
        if self.entry_room == self.route[0]:
            raise ValueError("entry_room must precede, not equal, the start room")
        if self.max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive")
        if self.checkpoint_reward < 0:
            raise ValueError("checkpoint_reward must be non-negative")

    def to_wire(self) -> dict[str, Any]:
        result = asdict(self)
        result["route"] = list(self.route)
        result.pop("max_episode_steps")
        # Checkpoint shaping is deliberately Python-side privileged reward
        # information; it never becomes a policy observation or game input.
        result.pop("checkpoints")
        result.pop("checkpoint_reward")
        return result


@dataclass(frozen=True)
class TaskManifest:
    schema_version: int
    area_sid: str
    main_route: tuple[str, ...]
    checkpoint_rooms: tuple[str, ...]
    room_max_episode_steps: int

    @classmethod
    def load(cls, path: Path) -> TaskManifest:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("schema_version") != 1:
            raise ValueError("task manifest schema_version must be 1")
        return cls(
            schema_version=1,
            area_sid=str(raw["area_sid"]),
            main_route=tuple(raw["main_route"]),
            checkpoint_rooms=tuple(raw["checkpoint_rooms"]),
            room_max_episode_steps=int(raw["room_max_episode_steps"]),
        )

    def room_tasks(self) -> tuple[Task, ...]:
        checkpoint_data = load_checkpoint_data()
        return tuple(
            Task(
                id=f"forsaken-room-{start}-to-{goal}",
                area_sid=self.area_sid,
                route=(start, goal),
                entry_room=None if index == 0 else self.main_route[index - 1],
                max_episode_steps=self.room_max_episode_steps,
                checkpoints=checkpoint_data.get(f"{start}->{goal}", ()),
            )
            for index, (start, goal) in enumerate(zip(self.main_route, self.main_route[1:]))
        )

    def segment_tasks(self) -> tuple[Task, ...]:
        boundaries = (self.main_route[0], *self.checkpoint_rooms, self.main_route[-1])
        tasks: list[Task] = []
        for index, (start, goal) in enumerate(zip(boundaries, boundaries[1:])):
            start_index = self.main_route.index(start)
            goal_index = self.main_route.index(goal)
            route = self.main_route[start_index : goal_index + 1]
            tasks.append(Task(
                id=f"forsaken-segment-{index + 1}",
                area_sid=self.area_sid,
                route=route,
                entry_room=None if start_index == 0 else self.main_route[start_index - 1],
                max_episode_steps=self.room_max_episode_steps * (len(route) - 1),
            ))
        return tuple(tasks)

    def chapter_task(self) -> Task:
        return Task(
            id="forsaken-full-chapter",
            area_sid=self.area_sid,
            route=self.main_route,
            max_episode_steps=self.room_max_episode_steps * (len(self.main_route) - 1),
        )


def manifest_path() -> Path:
    return Path(__file__).resolve().parents[2] / "config" / "tasks" / "forsaken_city.json"


def checkpoint_path() -> Path:
    return Path(__file__).resolve().parents[2] / "config" / "checkpoints" / "forsaken_city.json"


def load_checkpoint_data() -> dict[str, tuple[Checkpoint, ...]]:
    path = checkpoint_path()
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1 or not isinstance(raw.get("transitions"), dict):
        raise ValueError("checkpoint configuration must use schema_version 1 and contain transitions")
    return {
        transition: tuple(Checkpoint(**region) for region in regions)
        for transition, regions in raw["transitions"].items()
    }


def forsaken_manifest() -> TaskManifest:
    return TaskManifest.load(manifest_path())


BENCHMARK_TASK: Final = Task(
    id="jump-benchmark",
    area_sid=BENCHMARK_AREA,
    route=("jump_start", "jump_goal"),
    max_episode_steps=250,
)

DASH_TASK: Final = Task(
    id="dash-gap",
    area_sid=BENCHMARK_AREA,
    route=("dash_start", "dash_goal"),
    max_episode_steps=250,
)

GRAB_TASK: Final = Task(
    id="wall-grab",
    area_sid=BENCHMARK_AREA,
    route=("grab_start", "grab_goal"),
    max_episode_steps=300,
)

CONTROL_TASKS: Final = (BENCHMARK_TASK, DASH_TASK, GRAB_TASK)


def task_set(name: str) -> tuple[Task, ...]:
    manifest = forsaken_manifest()
    if name == "benchmark":
        return (BENCHMARK_TASK,)
    if name == "dash":
        return (DASH_TASK,)
    if name == "grab":
        return (GRAB_TASK,)
    if name == "forsaken-rooms":
        return manifest.room_tasks()
    if name == "forsaken-segments":
        return manifest.segment_tasks()
    if name == "forsaken-chapter":
        return (manifest.chapter_task(),)
    if name == "control-to-forsaken":
        return CONTROL_TASKS + manifest.room_tasks()
    raise ValueError(f"unknown task set {name!r}")
