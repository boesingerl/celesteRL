import pytest

from celeste_rl import hyprland
from celeste_rl.hyprland import Rectangle, grid_rectangles


def test_grid_is_in_bounds_non_overlapping_and_16_by_9() -> None:
    bounds = Rectangle(0, 0, 1600, 968)
    for count in (1, 2, 4, 8, 16):
        rectangles = grid_rectangles(count, bounds)
        assert len(rectangles) == count
        for rectangle in rectangles:
            assert rectangle.x >= bounds.x and rectangle.y >= bounds.y
            assert rectangle.x + rectangle.width <= bounds.x + bounds.width
            assert rectangle.y + rectangle.height <= bounds.y + bounds.height
            assert abs(rectangle.width / rectangle.height - 16 / 9) < 0.02
        for index, first in enumerate(rectangles):
            for second in rectangles[index + 1 :]:
                assert (
                    first.x + first.width <= second.x
                    or second.x + second.width <= first.x
                    or first.y + first.height <= second.y
                    or second.y + second.height <= first.y
                )


def test_monitor_geometry_uses_requested_monitor_not_focused_monitor(monkeypatch: pytest.MonkeyPatch) -> None:
    monitors = [
        {"name": "DP-1", "focused": True, "x": 0, "y": 0, "width": 1920, "height": 1080, "scale": 1, "reserved": [0, 0, 0, 0]},
        {"name": "eDP-1", "focused": False, "x": 1920, "y": 0, "width": 3200, "height": 2000, "scale": 2, "reserved": [0, 32, 0, 0]},
    ]
    monkeypatch.setattr(hyprland, "_hyprctl", lambda *args, **kwargs: monitors)
    name, bounds, scale = hyprland._monitor_geometry("eDP-1")
    assert name == "eDP-1" and scale == 2
    assert bounds == Rectangle(1920, 32, 1600, 968)


def test_monitor_geometry_rejects_missing_monitor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hyprland, "_hyprctl", lambda *args, **kwargs: [])
    with pytest.raises(RuntimeError, match="eDP-1.*unavailable"):
        hyprland._monitor_geometry("eDP-1")
