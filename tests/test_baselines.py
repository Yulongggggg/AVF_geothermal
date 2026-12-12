"""Architecture dimensions, training gradients and baseline protocol isolation."""

import json

import pytest
import torch

from geouno.baselines.models import BASELINES, build, load
from geouno.baselines import protocol
from geouno.baselines.table_metrics import summarize
from geouno.training.loss import objective
from geouno.training.synthetic import make_synthetic_pack


PARAMETERS = {
    "deeponet_p512": 1750530,
    "pod_deeponet": 141915522,
    "mionet": 30808514,
    "mionet_fnn": 32385476,
    "fno": 3152578,
    "ufno": 3936258,
    "unet": 1546146,
}


@pytest.mark.model_execution
@pytest.mark.parametrize("kind", BASELINES)
def test_published_baseline_dimensions_and_training_gradient(kind, tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        torch.manual_seed(20260915)
        bank = None
        if kind == "pod_deeponet":
            bank = tmp_path / "bank.pt"
            # A small backing tensor suffices to check the mode slice and the constant output.
            basis = torch.arange(1024, dtype=torch.float32)[None, :, None].expand(2, -1, 20480)
            torch.save(dict(split="train", basis=basis, mean=torch.zeros(2, 20480)), bank)
        model = build(kind, [11.32, 7.99], 1.6, bank)
        if kind == "pod_deeponet":
            assert model.p == 513 and not model.pod.requires_grad
            assert torch.equal(model.pod, basis[:, :512])
        if kind == "deeponet_p512":
            assert model.net.p == 512 and isinstance(model.net.trunk[-1], torch.nn.GELU)
        assert sum(p.numel() for p in model.parameters()) == PARAMETERS[kind]
        fields = torch.randn(1, 6, 160, 128)
        controls = torch.randn(1, 5)
        prediction = model(fields, controls)
        assert prediction.shape == (1, 2, 160, 128)
        assert torch.isfinite(prediction).all()
        loss, _ = objective(
            prediction,
            torch.randn_like(prediction),
            [1],
            model.scales,
            model.pressure_residual_scale,
            weight=0.2,
            kind="rmse",
        )
        loss.backward()
        assert all(p.grad is not None for p in model.parameters())
        norm = sum(p.grad.norm() for p in model.parameters())
        assert torch.isfinite(norm) and norm > 0
    finally:
        torch.set_num_threads(previous)


def test_baseline_protocol_separates_models_and_rejects_changed_data(tmp_path):
    pack = make_synthetic_pack(tmp_path / "pack", train=1, val=1, members=1)
    protocol.configure(pack, tmp_path / "runs")
    a, a_digest = protocol.freeze("unet", 20260915, smoke=True)
    b, b_digest = protocol.freeze("fno", 20260915, smoke=True)
    assert a != b and a_digest != b_digest
    assert protocol.freeze("unet", 20260915, smoke=True) == (a, a_digest)
    stats = json.loads((pack / "stats.json").read_text())
    stats["fields_std"][0] *= 2
    (pack / "stats.json").write_text(json.dumps(stats))
    with pytest.raises(ValueError, match="stats_sha256"):
        protocol.freeze("unet", 20260915, smoke=True)


def test_relative_l2_pools_time_before_averaging_scenarios():
    records = []
    for case, multiplier in (("a", 1), ("b", 2)):
        for ti, error, truth in ((0, 3, 4), (10, 4, 3)):
            row = dict(scenario=case, time_index=ti)
            for field in ("T", "P"):
                row.update(
                    {
                        field + "_field_rmse": error * multiplier,
                        field + "_truth_rms": truth,
                        field + "_mean_field_rmse": error,
                        field + "_mean_truth_rms": truth,
                        field + "_archive_field_rmse": error * multiplier,
                        field + "_archive_mean_field_rmse": error,
                        field + "_nearwell_rmse": 2 * error * multiplier,
                    }
                )
            records.append(row)
    values = summarize(records)
    assert values["all_T_relative"] == pytest.approx(1.5)
    assert values["ten_T_relative"] == pytest.approx(2)
    assert values["all_T_field_rmse"] == pytest.approx(5.25)
    assert values["all_T_nearwell_rmse"] == pytest.approx(10.5)


def test_models_and_strict_checkpoint_loading(tmp_path):
    assert set(PARAMETERS) == set(BASELINES)
    for kind in ("resnet", "attention_unet", "resid64_p1"):
        with pytest.raises(ValueError):
            build(kind, [1.0, 1.0], 1.0)
    for kind in ("geouno", "pod_deeponet"):
        with pytest.raises(ValueError, match="bank"):
            build(kind, [1.0, 1.0], 1.0)
    model = build("deeponet", [1.0, 1.0], 1.0)
    checkpoint = tmp_path / "best.pt"
    state = dict(model=model.state_dict(), model_config=model.config)
    torch.save(state, checkpoint)
    restored = load(checkpoint)
    assert not restored.training and restored.net.p == 512
    del state["model"]["net.bias"]
    torch.save(state, checkpoint)
    with pytest.raises(RuntimeError, match="Missing key"):
        load(checkpoint)
