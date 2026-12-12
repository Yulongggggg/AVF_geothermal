"""Check the geothermal comparison, continuation and fixed application run."""

import json
from collections import Counter

import pytest

from geouno import paper_forward as forward


def test_all_forward_tables():
    report = list(forward.checks())
    assert len({name for name, _, _ in report}) == len(report)
    assert Counter(name.split(" / ")[0] for name, _, _ in report) == {
        "Table 1": 99,
        "Table S3": 256,
        "Table S4": 9,
        "Table S5": 99,
        "Table S6": 9,
        "Table S15": 63,
        "Table S16": 139,
    }
    for name, computed, expected in report:
        assert isinstance(computed, (float, int)) and isinstance(expected, (float, int))
        assert computed == expected, name
    values = {name: value for name, value, _ in report}
    for model in ("FNO", "U-FNO", "U-Net", "DeepONet", "POD-DeepONet", "MIONet", "MIONet-FNN", "GeoUNO"):
        assert sum(name.startswith(f"Table 1 / {model} / ") for name in values) == 12
    assert values["Table 1 / GeoUNO / T_paired_rmse mean"] == 0.336
    assert values["Table 1 / GeoUNO / P_relative_l2 SD"] == 0.0006
    assert values["Table S3 / GeoUNO / 10y / T_mean_field_rmse mean"] == 0.572
    assert values["Table S4 / GeoUNO / trajectory well P90 RMSE / P"] == 0.830
    assert values["Table S5 / GeoUNO / trajectory / inj_P90_rmse mean"] == 0.837
    assert values["Table S6 / aggregate time ratio"] == 30521
    assert values["Table S15 / GeoUNO / test99 / 20260915 / 10y / T_paired_rmse"] == 0.839
    assert values["Table S15 / GeoUNO / validation198 / summary / trajectory / P_paired_rmse mean"] == 0.403
    assert values["Table S16 / GeoUNO / 10y / P_paired_rmse mean"] == 0.601


def test_selected_epochs_and_checkpoint():
    data = json.loads((forward.SOURCE / "runs.json").read_text())
    assert data["training_scenarios"] == 6582
    assert len({r["checkpoint_sha256"] for r in data["runs"]}) == 24
    early = set()
    for run in data["runs"]:
        scores = run["validation_scores"]
        epoch = data["validation_epochs"][scores.index(min(scores))]
        if epoch == 187:
            early.add((run["model"], run["seed"]))
        else:
            assert epoch == 198
        if run["model"] == "GeoUNO":
            assert run["parameters"] == 3_468_114
            assert run["stage1_checkpoint_sha256"] != run["checkpoint_sha256"]
            if run["seed"] == 20260915:
                assert run["checkpoint_sha256"].startswith("8c7913b6")
    assert early == {
        ("U-FNO", 20260916),
        ("U-Net", 20260915),
        ("U-Net", 20260916),
        ("U-Net", 20260917),
        ("POD-DeepONet", 20260916),
        ("POD-DeepONet", 20260917),
    }


def test_quantile_rmse_precedes_time_average():
    run = {"test198": {"inj_P90_mse": [1.0] * 10 + [9.0]}, "relative_l2": {"P_relative_l2": [0.2, 0.5]}}
    scores = forward._horizons(run, "test198")
    assert scores["trajectory"] == {"inj_P90_rmse": 13 / 11, "P_relative_l2": 0.2}
    assert scores["10y"] == {"inj_P90_rmse": 3.0, "P_relative_l2": 0.5}


@pytest.mark.parametrize("change", ["duplicate", "wrong_variant", "missing_time", "nonfinite", "changed_score"])
def test_checks_read_run_data(change, tmp_path, monkeypatch):
    data = json.loads((forward.SOURCE / "runs.json").read_text())
    run = data["runs"][0]
    scores = run["test198"]["T_paired_rmse"]
    if change == "duplicate":
        data["runs"][-1] = run
    elif change == "wrong_variant":
        run["variant"] = "unknown"
    elif change == "missing_time":
        scores.pop()
    elif change == "nonfinite":
        scores[-1] = float("nan")
    else:
        scores[-1] += 1.0
    (tmp_path / "runs.json").write_text(json.dumps(data))
    for name in ("reported.csv", "application.json"):
        (tmp_path / name).write_bytes((forward.SOURCE / name).read_bytes())
    monkeypatch.setattr(forward, "SOURCE", tmp_path)
    if change == "changed_score":
        assert any(c != e for _, c, e in forward.checks())
    else:
        with pytest.raises(ValueError):
            list(forward.checks())
