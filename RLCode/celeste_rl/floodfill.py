"""Conservative solid-tile flood fill for checkpoint inspection.

This intentionally models only player-sized free space. It does not claim
that a path is executable under Celeste's jump, gravity, stamina, or dash
physics; generated checkpoints are candidates for human review.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

TILE = 8
Point = tuple[int, int]  # tile column and player-foot row


@dataclass(frozen=True)
class RoomGeometry:
    name: str
    x: int
    y: int
    width: int
    height: int
    solids: tuple[str, ...]
    spawns: tuple[tuple[int, int], ...]

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> RoomGeometry:
        rows = tuple(str(value.get("solids", "")).splitlines())
        return cls(
            name=str(value["name"]),
            x=int(value["x"]),
            y=int(value["y"]),
            width=int(value["width"]),
            height=int(value["height"]),
            solids=rows,
            spawns=tuple((int(spawn["x"]), int(spawn["y"])) for spawn in value.get("spawns", [])),
        )

    @property
    def columns(self) -> int:
        return self.width // TILE

    @property
    def rows(self) -> int:
        return self.height // TILE

    def solid(self, column: int, row: int) -> bool:
        if not (0 <= column < self.columns and 0 <= row < self.rows):
            return True
        return row >= len(self.solids) or column >= len(self.solids[row]) or self.solids[row][column] != "0"

    def player_fits(self, point: Point) -> bool:
        """Approximate Madeline by one tile wide and two tiles tall."""
        column, foot = point
        return 0 <= column < self.columns and 2 <= foot <= self.rows and not (
            self.solid(column, foot - 1) or self.solid(column, foot - 2)
        )


def nearest_valid(room: RoomGeometry, point: Point) -> Point:
    valid = [
        (column, foot)
        for foot in range(2, room.rows + 1)
        for column in range(room.columns)
        if room.player_fits((column, foot))
    ]
    if not valid:
        raise ValueError(f"room {room.name} contains no player-sized free cells")
    return min(valid, key=lambda candidate: abs(candidate[0] - point[0]) + abs(candidate[1] - point[1]))


def spawn_point(room: RoomGeometry, entry: RoomGeometry | None = None) -> Point:
    if not room.spawns:
        return nearest_valid(room, (1, room.rows - 1))
    if entry is None or len(room.spawns) == 1:
        x, y = room.spawns[0]
    else:
        center_x = room.x + room.width / 2
        center_y = room.y + room.height / 2
        target_x = min(max(center_x, entry.x), entry.x + entry.width)
        target_y = min(max(center_y, entry.y), entry.y + entry.height)
        x, y = min(
            room.spawns,
            key=lambda spawn: (room.x + spawn[0] - target_x) ** 2 + (room.y + spawn[1] - target_y) ** 2,
        )
    return nearest_valid(room, (round(x / TILE), round(y / TILE)))


def exit_candidates(room: RoomGeometry, following: RoomGeometry) -> tuple[str, list[Point]]:
    left = max(room.x, following.x)
    right = min(room.x + room.width, following.x + following.width)
    top = max(room.y, following.y)
    bottom = min(room.y + room.height, following.y + following.height)

    candidates: list[Point] = []
    side: str
    if following.y + following.height == room.y and left < right:
        side = "top"
        candidates = [(column, 2) for column in range((left - room.x) // TILE, (right - room.x + TILE - 1) // TILE)]
    elif room.y + room.height == following.y and left < right:
        side = "bottom"
        candidates = [(column, room.rows) for column in range((left - room.x) // TILE, (right - room.x + TILE - 1) // TILE)]
    elif room.x + room.width == following.x and top < bottom:
        side = "right"
        candidates = [(room.columns - 1, foot) for foot in range((top - room.y) // TILE + 2, (bottom - room.y) // TILE + 1)]
    elif following.x + following.width == room.x and top < bottom:
        side = "left"
        candidates = [(0, foot) for foot in range((top - room.y) // TILE + 2, (bottom - room.y) // TILE + 1)]
    else:
        # Vanilla maps occasionally overlap room rectangles slightly. Choose
        # the nearest boundary in map space and let the overlay expose it.
        dx_left = abs((following.x + following.width) - room.x)
        dx_right = abs(following.x - (room.x + room.width))
        dy_top = abs((following.y + following.height) - room.y)
        dy_bottom = abs(following.y - (room.y + room.height))
        side = min(
            ((dx_left, "left"), (dx_right, "right"), (dy_top, "top"), (dy_bottom, "bottom")),
        )[1]
        if side in {"top", "bottom"}:
            start = max(0, (left - room.x) // TILE)
            stop = min(room.columns, (right - room.x + TILE - 1) // TILE)
            foot = 2 if side == "top" else room.rows
            candidates = [(column, foot) for column in range(start, stop)]
        else:
            start = max(2, (top - room.y) // TILE + 2)
            stop = min(room.rows + 1, (bottom - room.y) // TILE + 1)
            column = 0 if side == "left" else room.columns - 1
            candidates = [(column, foot) for foot in range(start, stop)]

    return side, [point for point in candidates if room.player_fits(point)]


def flood_path(room: RoomGeometry, start: Point, goals: list[Point]) -> tuple[set[Point], list[Point]]:
    queue = deque([start])
    previous: dict[Point, Point | None] = {start: None}
    goal_set = set(goals)
    reached: Point | None = None
    while queue:
        current = queue.popleft()
        if current in goal_set:
            reached = current
            break
        column, foot = current
        for candidate in ((column - 1, foot), (column + 1, foot), (column, foot - 1), (column, foot + 1)):
            if candidate not in previous and room.player_fits(candidate):
                previous[candidate] = current
                queue.append(candidate)
    # Continue after reaching the goal so the overlay shows the entire
    # connected component, not only the search prefix.
    while queue:
        current = queue.popleft()
        column, foot = current
        for candidate in ((column - 1, foot), (column + 1, foot), (column, foot - 1), (column, foot + 1)):
            if candidate not in previous and room.player_fits(candidate):
                previous[candidate] = current
                queue.append(candidate)
    if reached is None:
        return set(previous), []
    path = []
    cursor: Point | None = reached
    while cursor is not None:
        path.append(cursor)
        cursor = previous[cursor]
    path.reverse()
    return set(previous), path


def checkpoint_points(path: list[Point], spacing: int = 10) -> list[Point]:
    if len(path) <= 2:
        return path
    selected = [path[0]]
    previous_direction: Point | None = None
    last_index = 0
    for index in range(1, len(path)):
        direction = (path[index][0] - path[index - 1][0], path[index][1] - path[index - 1][1])
        if previous_direction is not None and direction != previous_direction and index - last_index >= 3:
            selected.append(path[index - 1])
            last_index = index - 1
        elif index - last_index >= spacing:
            selected.append(path[index])
            last_index = index
        previous_direction = direction
    if selected[-1] != path[-1]:
        selected.append(path[-1])
    return selected
