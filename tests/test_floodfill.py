from celeste_rl.floodfill import RoomGeometry, checkpoint_points, exit_candidates, flood_path


def room(name: str, x: int, rows: tuple[str, ...]) -> RoomGeometry:
    return RoomGeometry(name, x, 0, len(rows[0]) * 8, len(rows) * 8, rows, ())


def test_flood_path_routes_around_solid_column() -> None:
    geometry = room("start", 0, ("00000", "00000", "00000", "00100", "00100", "11111"))
    reachable, path = flood_path(geometry, (0, 5), [(4, 5)])
    assert (4, 5) in reachable
    assert path[0] == (0, 5)
    assert path[-1] == (4, 5)
    assert len(path) > 5


def test_right_exit_uses_overlap_with_following_room() -> None:
    start = room("start", 0, ("0000", "0000", "0000", "1111"))
    following = room("goal", 32, ("0000", "0000", "0000", "1111"))
    side, points = exit_candidates(start, following)
    assert side == "right"
    assert points
    assert all(point[0] == 3 for point in points)


def test_checkpoint_spacing_is_sparse() -> None:
    path = [(column, 3) for column in range(25)]
    assert checkpoint_points(path, spacing=10) == [(0, 3), (10, 3), (20, 3), (24, 3)]
