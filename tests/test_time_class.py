import pytest

from chess_agent.data.time_class import classify_time_control


@pytest.mark.parametrize(
    "time_control,expected",
    [
        ("60", "bullet"),
        ("300", "blitz"),
        ("600", "rapid"),
        ("600+5", "rapid"),
        ("1800", "classical"),
        ("1/259200", "daily"),
        ("", "unknown"),
        (None, "unknown"),
        ("not-a-number", "unknown"),
    ],
)
def test_classify_time_control(time_control, expected):
    assert classify_time_control(time_control) == expected
