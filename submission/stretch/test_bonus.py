import pytest

from submission.stretch.dr_grpo import aggregate_dr_grpo
from submission.stretch.json_verifier import verify_json
from rlvr.objectives import aggregate_loss


@pytest.mark.parametrize(
    ("text", "answer", "score"),
    [
        ('{"net_quantity": 12}', "12", 1.0),
        ('{"net_quantity": -12}', "-12", 1.0),
        ('{"net_quantity": 0}', "0", 1.0),
        ('{"net_quantity": 12, "net_quantity": 12}', "12", 0.0),
        ('{"net_quantity": true}', "1", 0.0),
        ('{"net_quantity": false}', "0", 0.0),
        ('{"net_quantity": 11}', "12", 0.0),
        ('{"net_quantity": 12.0}', "12", 0.0),
        ('{"net_quantity": "12"}', "12", 0.0),
        ('{"net_quantity": 12} trailing', "12", 0.0),
        ('{"net_quantity": 12, "other": 1}', "12", 0.0),
        ('[{"net_quantity": 12}]', "12", 0.0),
        ('{"net_quantity": 12}', "012", 0.0),
    ],
)
def test_json_verifier(text, answer, score):
    assert verify_json(text, answer) == score


def test_masked_dr_grpo_matches_hand_calculation():
    losses = [[-1, 50], [1, 1, 1]]
    mask = [[1, 0], [1, 1, 1]]
    assert aggregate_loss(losses, mask, "grpo") == 0.0
    assert aggregate_loss(losses, mask, "dapo") == 0.5
    assert aggregate_dr_grpo(losses, mask, max_completion_length=4) == 0.25


def test_dr_grpo_empty_and_invalid():
    assert aggregate_dr_grpo([], [], 4) == 0.0
    assert aggregate_dr_grpo([[], [3]], [[], [0]], 4) == 0.0
    with pytest.raises(ValueError):
        aggregate_dr_grpo([[1, 2]], [[1, 1]], 1)
    with pytest.raises(ValueError):
        aggregate_dr_grpo([[1]], [[True]], 4)
