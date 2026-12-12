"""Independent examples of the S7.2 definitions and their aggregation."""

import numpy as np
import pytest
import torch

from geouno import paper_co2
from geouno.co2.evaluate import evaluate
from geouno.co2.metrics import case_metrics, mean_metrics


def test_plume_support_case_range_and_correlations():
    # One plume cell at t=0, three at t=1. At the threshold the cell stays outside.
    ref = np.array([[[0.5, 0.001, 0, 9], [0, 1, 2, 9]], [[0, 0.3, 0.4, 9], [2, 3, 5, 9]]])
    pred = np.array([[[0.7, 0, -0.001, 8], [1, 2, 3, 8]], [[-0.1, 0.3, 0.4, 8], [3, 4, 6, 8]]])
    pred[:, :, -1] = np.nan  # outside the reservoir
    actual = case_metrics(ref, pred, [1, 1, 1, 0])
    assert actual["MPE"] == pytest.approx((0.2 + 0.1 / 3) / 2)
    assert actual["MRE"] == pytest.approx(1 / 5)
    assert actual["R2_plume"] == pytest.approx(np.corrcoef([0.5, 0, 0.3, 0.4], [0.7, -0.1, 0.3, 0.4])[0, 1] ** 2)
    assert actual["R2_p"] == pytest.approx(1.0)
    for a in (ref, pred):
        a[:, 1] = a[:, 1] * 18.772821433027488 + 4.172939172019009
    assert case_metrics(ref, pred, [1, 1, 1, 0]) == pytest.approx(actual)
    perfect = case_metrics(ref, ref, [1, 1, 1, 0])
    assert mean_metrics([perfect, actual])["MPE"] == pytest.approx(actual["MPE"] / 2)


def test_reject_undefined_scores():
    ref = np.array([[[0.0, 0.0], [1, 2]], [[0.1, 0.2], [3, 4]]])
    with pytest.raises(ValueError, match="plume"):
        case_metrics(ref, ref)
    ref[0, 0, 0] = 0.3
    pred = ref.copy()
    pred[:, 1] = 1
    with pytest.raises(ValueError, match="constant"):
        case_metrics(ref, pred)
    with pytest.raises(ValueError, match="range"):
        case_metrics(pred, ref)
    with pytest.raises(ValueError, match="mask"):
        case_metrics(ref, ref, [0, 0])
    with pytest.raises(ValueError, match="Non-finite"):
        case_metrics(ref, ref * np.nan)


def test_test_set_batches_span_cases():
    class Data(list):
        split = "test"
        cases = [2, 4]

    class Prediction(torch.nn.Module):
        def forward(self, field, scalar):
            return field[:, 6:]

    data = Data()
    expected = []
    for case in data.cases:
        target = torch.arange(24 * 4, dtype=torch.float32).reshape(24, 2, 1, 2) / 128
        field = torch.ones(24, 8, 1, 2)
        field[:, 6:] = target + 0.01234 * case
        data.extend((field[t], torch.zeros(6), target[t], case, t) for t in range(24))
        expected.append(case_metrics(target.numpy(), field[:, 6:].half().numpy()))
    result = evaluate(Prediction(), data, "cpu", 17, [1.0, 1.0], 0)
    assert result["samples"] == 48
    assert result["summary"] == pytest.approx(mean_metrics(expected))
    assert [r["case"] for r in result["cases"]] == data.cases
    data.pop()
    with pytest.raises(ValueError, match="Incomplete"):
        evaluate(Prediction(), data, "cpu", 17, [1.0, 1.0], 0)


def test_table_checks_and_unrounded_best():
    checks = list(paper_co2.checks())
    assert len(checks) == len({name for name, _, _ in checks}) == 52
    assert all(type(value) is float and value == expected for _, value, expected in checks)
    rows = paper_co2.table()
    assert rows["ufno"][1] is None
    assert rows["ufno"][0] == pytest.approx([0.01633260645, 0.00678799751, 0.98160623103, 0.99158634678])
    best = [fn(rows, key=lambda model: rows[model][0][i]) for i, fn in enumerate((min, min, max, max))]
    assert best == ["podmix1024_p1", "podmix512_p1", "podmix1024_p1", "podmix512_p1"]


def test_missing_case_rejected(tmp_path, monkeypatch):
    source = tmp_path / "incomplete.csv"
    source.write_text("\n".join(paper_co2.SOURCE.read_text().splitlines()[:-1]))
    monkeypatch.setattr(paper_co2, "SOURCE", source)
    with pytest.raises(ValueError, match="499"):
        list(paper_co2.checks())
