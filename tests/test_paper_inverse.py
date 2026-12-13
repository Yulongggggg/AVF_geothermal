"""Regression tests for the application cohort and the printed inverse results."""
import csv
import math

import numpy as np
import pytest

from geouno import paper_inverse as paper
from geouno import tasks
from geouno.monitoring import configurations


def test_all_printed_inverse_values():
    checks = list(paper.checks())
    assert len({name for name, _, _ in checks}) == len(checks) == 706
    for name, value, target in checks:
        assert isinstance(value, (float, int)) and isinstance(target, (float, int))
        assert math.isfinite(value) and value == target, name
    assert sum(name.startswith("Table 2 ") for name, *_ in checks) == 50
    assert sum(name.startswith("monitoring_channels ") for name, *_ in checks) == 22 * 9
    assert {name: value for name, value, _ in checks if name.startswith("Abstract ")} == {
        "Abstract pressure field RMSE reduction (%)": 97,
        "Abstract temperature field RMSE reduction (%)": 45,
        "Abstract nine-location near-producer RMSE reduction (%)": 39,
    }


def test_forecast_and_task_score_cohorts_match():
    reference = tasks.reference_scores()
    expected = {tasks.reference_key(paper.PRIMARY, case, method) for case in paper.CASES
                for method in ("prior", "static_prior", "map", "nuts")}
    for config in configurations():
        method = "esmda" if config["channels"] else "static"
        for case in paper.CASES[:config.get("test_limit")]:
            expected.add(tasks.reference_key(config["key"], case, method))
    assert len(expected) == 1560 and set(reference) == expected
    with (paper.SOURCE / "forecasts.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(expected) and {r["task"] for r in rows} == expected
    for row in rows:
        scores = reference[row["task"]]
        point = row["task"].endswith("/map")
        assert scores["members"] == (1 if point else 256)
        # The archived scorer uses the stored field dtypes. The table uses FP64 reductions.
        assert float(row["logk_rmse"]) == pytest.approx(scores["permeability_rmse"], rel=2e-7)
        for i, ch in enumerate(paper.CHANNELS):
            assert float(row[ch + "_field_rmse"]) == pytest.approx(scores["field_rmse"][i], rel=2e-7)
            if point:
                assert row[ch + "_width90"] == "" and scores["blocks"][ch]["posterior_interval"] is None
            else:
                assert float(row[ch + "_width90"]) == pytest.approx(scores["blocks"][ch]["raw"]["width90"])


def test_means_are_computed_before_percentage_and_rounding():
    data = paper.forecasts()
    assert len(data) == 68
    assert len(data["multiwell_opt9_Tk_noise2"]["temperature_field_rmse"]) == 6
    assert len(data["multiwell_opt9_Tk"]["temperature_field_rmse"]) == 24
    guided = data["multiwell_opt9"]["temperature_nearwell_rmse"]
    space = data["multiwell_space9"]["temperature_nearwell_rmse"]
    assert 100 * (1 - guided.mean() / space.mean()) == pytest.approx(39.3183578549)
    assert np.mean(guided / space) > 1
    temp = data[paper.PRIMARY]["temperature_field_rmse"]
    prior = data["prior"]["temperature_field_rmse"]
    assert 100 * (1 - temp.mean() / prior.mean()) == pytest.approx(45.4934194813)


def test_nuts_comparison_keeps_test_04():
    data = paper.forecasts()["nuts"]["temperature_field_rmse"]
    assert len(data) == 24
    assert round(float(data.mean()), 3) == 6.719
    assert round(float(np.delete(data, 3).mean()), 3) == 6.687


def test_duplicate_forecast_is_rejected(tmp_path, monkeypatch):
    source = paper.SOURCE / "forecasts.csv"
    with source.open() as stream:
        header, row = next(stream), next(stream)
    (tmp_path / "forecasts.csv").write_text(header + row + row)
    monkeypatch.setattr(paper, "SOURCE", tmp_path)
    with pytest.raises(ValueError, match="Duplicate task"):
        paper.forecasts()


def test_forward_projection_uses_only_matched_complete_realizations():
    fe, geo = paper._forward_times()
    assert fe.shape == geo.shape == (102,)
    assert round(fe.mean() / geo.mean()) == 768
    assert round(fe.mean() * 2048 / 3600, 1) == 110.5
    assert round(geo.mean() * 2048 / 60, 1) == 8.6


def test_multi_source_comparison_normalizes_before_averaging():
    data = paper.forecasts()
    obs = data["multiwell_opt9_T"]["pressure_field_rmse"]
    prior = data["prior"]["pressure_field_rmse"]
    assert np.mean(obs / prior) == pytest.approx(1.856892109)
    assert np.mean(obs) < np.mean(prior)
