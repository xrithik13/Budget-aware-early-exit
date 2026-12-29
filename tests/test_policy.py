import torch

from exit_rules import run_policy, score

COSTS = torch.tensor([0.31, 0.57, 1.05])
LABELS = torch.tensor([0, 1, 2])
PREDS = torch.tensor([[0, 9, 9], [9, 1, 9], [9, 9, 2]])  # exit k is right only on image k
SCORES = [torch.tensor([0.9, 0.1, 0.1]), torch.tensor([0.9, 0.9, 0.1])]


def test_each_image_leaves_at_first_confident_exit():
    acc, cost, share = run_policy(PREDS, LABELS, SCORES, 0.5, 0.5, COSTS)
    assert acc == 100.0
    assert abs(cost - COSTS.mean().item()) < 1e-6
    assert all(abs(s - 1 / 3) < 1e-6 for s in share)


def test_infinite_thresholds_use_the_full_network():
    _, cost, share = run_policy(PREDS, LABELS, SCORES, float("inf"), float("inf"), COSTS)
    assert share == [0.0, 0.0, 1.0]
    assert abs(cost - 1.05) < 1e-6


def test_every_rule_scores_a_sure_prediction_higher():
    sure, unsure = torch.tensor([[9.0, 0.0, 0.0]]), torch.tensor([[1.0, 0.9, 0.8]])
    for rule in ("confidence", "margin", "entropy"):
        assert score(sure, rule) > score(unsure, rule)
