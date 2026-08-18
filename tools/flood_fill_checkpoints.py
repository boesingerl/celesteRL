#!/usr/bin/env python3
"""Render candidate checkpoint overlays from Celeste solid tiles."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from celeste_rl.floodfill import (
    TILE,
    RoomGeometry,
    checkpoint_points,
    exit_candidates,
    flood_path,
    spawn_point,
)

SCALE = 4


def load_map(repo: Path, loenn: Path, map_path: Path, rooms: list[str]) -> dict:
    command = [
        "luajit",
        str(repo / "tools" / "extract_celeste_map.lua"),
        str(loenn),
        str(map_path),
        *rooms,
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def rectangle(draw: ImageDraw.ImageDraw, point: tuple[int, int], color: str, radius: int = 2) -> None:
    column, foot = point
    x = column * SCALE
    y = (foot - 2) * SCALE
    draw.rectangle(
        ((x - radius, y - radius), (x + SCALE + radius, y + 2 * SCALE + radius)),
        outline=color,
        width=2,
    )


def render(
    room: RoomGeometry,
    following: RoomGeometry,
    output: Path,
    entry: RoomGeometry | None = None,
) -> dict:
    start = spawn_point(room, entry)
    exit_side, goals = exit_candidates(room, following)
    reachable, path = flood_path(room, start, goals)
    checkpoints = checkpoint_points(path)
    image = Image.new("RGB", (room.columns * SCALE, room.rows * SCALE), "#171923")
    draw = ImageDraw.Draw(image)

    for row in range(room.rows):
        for column in range(room.columns):
            box = (column * SCALE, row * SCALE, (column + 1) * SCALE - 1, (row + 1) * SCALE - 1)
            if room.solid(column, row):
                draw.rectangle(box, fill="#555b6e")
            elif (column, row + 1) in reachable or (column, row + 2) in reachable:
                draw.rectangle(box, fill="#17334d")

    if path:
        centers = [((column + 0.5) * SCALE, (foot - 1) * SCALE) for column, foot in path]
        draw.line(centers, fill="#ffd166", width=2)
    for goal in goals:
        rectangle(draw, goal, "#ef476f", 0)
    for checkpoint in checkpoints[1:-1]:
        rectangle(draw, checkpoint, "#c77dff", SCALE * 2)
    rectangle(draw, start, "#06d6a0")

    output.parent.mkdir(parents=True, exist_ok=True)
    image.resize((image.width * 2, image.height * 2), Image.Resampling.NEAREST).save(output)
    return {
        "room": room.name,
        "next_room": following.name,
        "exit_side": exit_side,
        "start_tile": list(start),
        "exit_tiles": [list(point) for point in goals],
        "reachable_player_positions": len(reachable),
        "geometric_path_found": bool(path),
        "path_length_tiles": max(0, len(path) - 1),
        "candidate_checkpoints": [
            {
                "tile": list(point),
                "world": [room.x + point[0] * TILE, room.y + point[1] * TILE],
                "suggested_half_extent": [16, 16],
            }
            for point in checkpoints[1:-1]
        ],
        "warning": "geometric flood fill only; route is not validated against Celeste movement physics",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path)
    parser.add_argument("--loenn", type=Path, required=True)
    parser.add_argument("--route", nargs="+", required=True, help="ordered room names")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/flood-fill"))
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    decoded = load_map(repo, args.loenn, args.map, args.route)
    by_name = {room["name"]: RoomGeometry.from_json(room) for room in decoded["rooms"]}
    missing = [name for name in args.route if name not in by_name]
    if missing:
        parser.error(f"rooms not found in map: {', '.join(missing)}")

    results = []
    for index, (room_name, next_name) in enumerate(zip(args.route, args.route[1:])):
        output = args.output_dir / f"{room_name}-to-{next_name}.png"
        entry = None if index == 0 else by_name[args.route[index - 1]]
        results.append(render(by_name[room_name], by_name[next_name], output, entry))
        print(output)
    manifest = args.output_dir / "candidates.json"
    manifest.write_text(json.dumps({"transitions": results}, indent=2) + "\n", encoding="utf-8")
    print(manifest)


if __name__ == "__main__":
    main()
