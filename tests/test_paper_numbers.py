"""Current manuscript tables and abstract claims recompute from bundled Source Data."""

from collections import Counter
import hashlib
from pathlib import Path

from geouno import paper


def test_all_printed_values_recompute():
    report = paper.check()
    assert Counter(row[0] for row in report) == {"forward": 674, "inverse": 706, "co2": 52}
    assert all(ok for *_, ok in report), [r for r in report if not r[-1]]


def test_mismatch_exit_status(monkeypatch, capsys):
    monkeypatch.setattr(paper, "SECTIONS", {"example": paper.paper_forward})
    monkeypatch.setattr(paper.paper_forward, "checks", lambda: [("RMSE", 0.336, 0.335)])
    assert paper.main() == 1
    assert 'RMSE' in capsys.readouterr().out


def test_source_data_hashes():
    root = paper.SOURCE
    recorded = []
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, rel = line.split(None, 1)
        recorded.append(rel.strip())
        assert hashlib.sha256(Path(root, rel.strip()).read_bytes()).hexdigest() == digest, rel
    actual = {
        path.relative_to(root).as_posix() for path in root.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS" and "__pycache__" not in path.parts
    }
    assert len(recorded) == len(set(recorded))
    assert set(recorded) == actual


def test_co2_figure_cases_and_active_layers():
    import numpy as np

    with np.load(paper.SOURCE / "pod512/figures/co2_predictions.npz") as fields:
        np.testing.assert_array_equal(fields["test_case"], [221, 240, 148, 428])
        np.testing.assert_array_equal(fields["step"], [12, 18, 24])
        for case, height in zip(fields["test_case"], [22, 5, 16, 60], strict=True):
            for key in ("gas_saturation", "pressure_bar"):
                a = fields[f"case_{case}_{key}"]
                assert a.shape == (3, height, 200)
                assert np.isfinite(a).all()
