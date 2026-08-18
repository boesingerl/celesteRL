"""Arrange Celeste benchmark windows on a dedicated Hyprland workspace."""

from __future__ import annotations

import json
import math
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Any


TITLE = re.compile(r"^celesteRL \[(\d+)]$")


@dataclass(frozen=True)
class Rectangle:
    x: int
    y: int
    width: int
    height: int


def grid_rectangles(
    count: int,
    bounds: Rectangle,
    gap: int = 8,
    max_size: tuple[int, int] | None = None,
) -> list[Rectangle]:
    """Choose the largest centered grid of 16:9 windows within bounds."""
    if count < 1:
        raise ValueError("window count must be positive")
    best: tuple[int, int, int, int] | None = None
    for columns in range(1, count + 1):
        rows = math.ceil(count / columns)
        available_width = bounds.width - gap * (columns - 1)
        available_height = bounds.height - gap * (rows - 1)
        if available_width <= 0 or available_height <= 0:
            continue
        width = available_width // columns
        height = min(round(width * 9 / 16), available_height // rows)
        width = min(width, round(height * 16 / 9))
        if max_size is not None:
            width = min(width, max_size[0])
            height = min(height, max_size[1])
        area = width * height
        candidate = (area, -abs(columns - rows), columns, rows)
        if best is None or candidate > best:
            best = candidate
    if best is None:
        raise ValueError("monitor bounds are too small for the requested grid")
    _, _, columns, rows = best
    width = min(
        (bounds.width - gap * (columns - 1)) // columns,
        round(((bounds.height - gap * (rows - 1)) // rows) * 16 / 9),
    )
    height = round(width * 9 / 16)
    if max_size is not None:
        width = min(width, max_size[0])
        height = min(height, max_size[1])
    grid_height = rows * height + (rows - 1) * gap
    top = bounds.y + (bounds.height - grid_height) // 2
    rectangles: list[Rectangle] = []
    for index in range(count):
        row, column = divmod(index, columns)
        items = min(columns, count - row * columns)
        row_width = items * width + (items - 1) * gap
        left = bounds.x + (bounds.width - row_width) // 2
        rectangles.append(Rectangle(left + column * (width + gap), top + row * (height + gap), width, height))
    return rectangles


def _hyprctl(*arguments: str, json_output: bool = False) -> Any:
    command = ["hyprctl"]
    if json_output:
        command.append("-j")
    command.extend(arguments)
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(result.stdout) if json_output else result.stdout.strip()


def _monitor_geometry(requested: str) -> tuple[str, Rectangle, float]:
    monitors = _hyprctl("monitors", json_output=True)
    monitor = next((item for item in monitors if item["name"] == requested), None)
    if monitor is None:
        available = ", ".join(str(item["name"]) for item in monitors) or "none"
        raise RuntimeError(f"Celeste monitor {requested!r} is unavailable (available: {available})")
    left, top, right, bottom = monitor.get("reserved", [0, 0, 0, 0])
    scale = float(monitor["scale"])
    bounds = Rectangle(
        round(monitor["x"] + left),
        round(monitor["y"] + top),
        round(monitor["width"] / scale - left - right),
        round(monitor["height"] / scale - top - bottom),
    )
    return str(monitor["name"]), bounds, scale


def _lua_string(value: str) -> str:
    return json.dumps(value)


def _dispatch(expression: str) -> None:
    _hyprctl("dispatch", expression)


def arrange(
    instances: int,
    workspace: str = "name:celesteRL",
    timeout: float = 30.0,
    monitor: str = "eDP-1",
) -> None:
    _, bounds, scale = _monitor_geometry(monitor)
    # Hyprland 0.56 dispatchers are typed Lua expressions rather than the old
    # comma-separated dispatcher syntax.
    _dispatch(f"hl.dsp.focus({{ monitor = {_lua_string(monitor)} }})")
    _dispatch(f"hl.dsp.focus({{ workspace = {_lua_string(workspace)} }})")
    deadline = time.monotonic() + timeout
    windows: dict[int, tuple[str, bool]] = {}
    while time.monotonic() < deadline:
        windows = {
            int(match.group(1)): (str(client["address"]), bool(client["floating"]))
            for client in _hyprctl("clients", json_output=True)
            if (match := TITLE.fullmatch(str(client.get("title", ""))))
        }
        if all(index in windows for index in range(instances)):
            break
        time.sleep(0.25)
    missing = [index for index in range(instances) if index not in windows]
    if missing:
        raise RuntimeError(f"timed out waiting for Celeste windows: {missing}")
    native_size = (round(960 / scale), round(540 / scale))
    rectangles = grid_rectangles(instances, bounds, max_size=native_size)
    for index, rectangle in enumerate(rectangles):
        address, floating = windows[index]
        selector = f"address:{address}"
        _dispatch(
            "hl.dsp.window.move({ "
            f"workspace = {_lua_string(workspace)}, follow = false, window = {_lua_string(selector)} "
            "})"
        )
        if not floating:
            _dispatch(
                "hl.dsp.window.float({ "
                f"action = \"toggle\", window = {_lua_string(selector)} "
                "})"
            )
        _dispatch(
            "hl.dsp.window.resize({ "
            f"x = {rectangle.width}, y = {rectangle.height}, relative = false, window = {_lua_string(selector)} "
            "})"
        )
        _dispatch(
            "hl.dsp.window.move({ "
            f"x = {rectangle.x}, y = {rectangle.y}, relative = false, window = {_lua_string(selector)} "
            "})"
        )
    _dispatch(f"hl.dsp.focus({{ monitor = {_lua_string(monitor)} }})")
    _dispatch(f"hl.dsp.focus({{ workspace = {_lua_string(workspace)} }})")
