"""Scenario sampling, fixed POD initialization and the common 198-epoch schedule."""

import math

import pytest
import torch

from geouno.baselines import protocol
from geouno.baselines.models import build
from geouno.training.data import EpochScenarios, ScenarioPairs
from geouno.training.synthetic import make_synthetic_pack


def test_schedule_and_validation_epochs():
    rates = [protocol.learning_rate(i) for i in range(198)]
    assert rates[0] == 3e-4
    assert rates[98] == pytest.approx(3e-4 * (0.05 + 0.475 * (1 + math.cos(math.pi * 98 / 99))))
    assert rates[99] == pytest.approx(1.575e-4)
    assert rates[-1] == pytest.approx(1.50179368e-5, abs=1e-13)
    assert [i for i in range(1, 198) if rates[i] > rates[i - 1]] == [99]
    assert [i for i in range(198) if protocol.validation_due(i)] == [0, *range(10, 198, 11)]


def test_selection_uses_four_rmse_ratios():
    reference = dict(summary={"10": dict(T_rmse=1, P_rmse=2), "all_evaluated_times": dict(T_rmse=3, P_rmse=4)})
    result = dict(summary={"10": dict(T_rmse=2, P_rmse=6), "all_evaluated_times": dict(T_rmse=12, P_rmse=20)})
    assert protocol.score(result, reference) == 3.5


def test_dataset_groups_members_by_scenario(tmp_path):
    pack = make_synthetic_pack(tmp_path / "pack", train=4, val=2, members=3)
    data = ScenarioPairs(pack, "train")
    field, scalar, truth, n = data[(0, 10)]
    assert len(data) == 4 and n == 3
    assert field.shape == (3, 6, 160, 128) and scalar.shape == (3, 5) and truth.shape == (3, 2, 160, 128)
    assert torch.isfinite(field).all()
    sampler = EpochScenarios(data, 20260915 + 3000)
    visits = [[] for _ in range(len(data))]
    for epoch in range(198):
        sampler.epoch = epoch
        order = list(sampler)
        assert sorted(i for i, _ in order) == list(range(len(data)))
        for i, t in order:
            visits[i].append(t)
    for times in visits:
        assert sorted(times[:11]) == list(range(11))
        assert times == times[:11] * 18


@pytest.mark.model_execution
def test_geouno_training_bank_and_gradients(tmp_path):
    path = tmp_path / "bank.pt"
    basis = torch.randn(2, 1, 20480).expand(-1, 1024, -1)
    mean = torch.randn(2, 20480)
    torch.save(dict(basis=basis, mean=mean, split="train"), path)
    model = build("geouno", [11.32, 7.99], 1.6, path)
    assert model.config["variant"] == "podmix512_p1"
    assert not hasattr(model, "trunk")
    assert model.pod.shape == (2, 512, 160, 128) and not model.pod.requires_grad
    assert torch.equal(model.pod.flatten(2), basis[:, :512])
    expected = -torch.einsum("cn,crn->cr", mean, model.pod.flatten(2)) / 20480
    torch.testing.assert_close(model.mode_bias, expected)
    assert torch.equal(model.mode_weight, model.mode_weight[:, :1].expand_as(model.mode_weight))
    fields = torch.randn(1, 6, 160, 128)
    fields[:, 4:] = 0
    outputs = model.train()(fields, torch.randn(1, 5))
    assert outputs.shape == (1, 2, 160, 128)
    outputs.square().mean().backward()
    assert torch.isfinite(model.mode_bias.grad).all()
    assert model.mode_weight.grad.norm() > 0 and model.pod.grad is None
