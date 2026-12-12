"""The compatibility command and the published 24 runs follow the same protocol."""

from collections import Counter

import numpy as np
import pytest
import torch

from geouno import common99
from geouno.artifacts import resource
from geouno.baselines import protocol
from geouno.baselines.models import BASELINES, GEOUNO
from geouno.baselines.table_metrics import field_record, summarize
from geouno.training.train import main as train_geouno


def test_all_comparison_runs_match_the_shared_protocol():
    data = protocol.read(resource("source_data/pod512/forward/runs.json"))
    expected = {(kind, seed) for kind in (*BASELINES, GEOUNO) for seed in protocol.SEEDS}
    assert len(expected) == len(data["runs"]) == 24
    assert {(r["variant"], r["seed"]) for r in data["runs"]} == expected
    assert len(data["test_members"]) == 618 and sum(data["test_members"]) == 8621
    epochs = [i + 1 for i in range(198) if protocol.validation_due(i)]
    assert data["validation_epochs"] == epochs
    selected = Counter()
    for run in data["runs"]:
        variant, seed = run["variant"], run["seed"]
        recipe = protocol.recipe(variant, seed)
        assert recipe["epochs"] == 198 and recipe["first_stage_epochs"] == 99
        assert recipe["batch_scenarios"] == 8 and recipe["initialization"] == "scratch"
        scores = run["validation_scores"]
        assert len(scores) == len(epochs) and np.isfinite(scores).all()
        best = epochs[np.argmin(scores)]
        selected[best] += 1
        assert all(len(v) == 11 for v in run["test198"].values())
        if variant == GEOUNO:
            assert best == 198 and run["parameters"] == 3_468_114
            if seed == 20260915:
                assert run["checkpoint_sha256"] == "8c7913b608e76afd696606f92837c7baa331c76a15680275ab3cee8015fcddea"
    assert selected == {187: 6, 198: 18}


def test_both_commands_require_a_bank_before_loading_data():
    common = ["--pack", "fe-pack", "--out", "runs"]
    with pytest.raises(SystemExit, match="2"):
        train_geouno(common)
    with pytest.raises(SystemExit, match="2"):
        common99.main([*common, "--model", "pod_deeponet"])


def test_field_score_precision_and_repeated_records():
    truth = torch.ones(1, 2, 160, 128)
    pred = truth + 0.0001
    mask = np.zeros((160, 128), dtype=bool)
    mask[80, 64] = True
    record = field_record(pred, truth, truth.numpy(), [mask, mask])
    row = dict(scenario="a", time_index=10, **record)
    scores = summarize([row])
    assert scores["ten_T_field_rmse"] > 0
    assert scores["ten_T_relative"] == scores["ten_T_nearwell_rmse"] == 0
    assert scores["all_P_mean_relative"] == 0
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([row, row])
