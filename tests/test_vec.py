import pytest

from celeste_rl.vec import endpoints_from_count, rollout_steps


def test_parallel_endpoints_and_fixed_combined_rollout() -> None:
    assert endpoints_from_count(4) == [
        "tcp://127.0.0.1:7777",
        "tcp://127.0.0.1:7778",
        "tcp://127.0.0.1:7779",
        "tcp://127.0.0.1:7780",
    ]
    assert [rollout_steps(count) for count in (1, 2, 4, 8, 16)] == [512, 256, 128, 64, 32]


@pytest.mark.parametrize("count", [0, 3, 7])
def test_invalid_rollout_instance_count(count: int) -> None:
    with pytest.raises(ValueError):
        rollout_steps(count)


def test_endpoint_port_range_is_validated() -> None:
    with pytest.raises(ValueError):
        endpoints_from_count(2, 65535)
