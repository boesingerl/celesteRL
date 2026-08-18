from celeste_rl.sweep import select_winner


def record(instances: int, rate: float) -> dict:
    return {"ppo": {"instances": instances, "decisions_per_second": rate}}


def test_selects_smallest_cluster_within_five_percent() -> None:
    winner = select_winner([record(2, 90), record(4, 96), record(8, 100), record(16, 99)])
    assert winner["ppo"]["instances"] == 4
