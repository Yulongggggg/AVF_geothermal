"""Chain merging rejects unrelated, truncated and corrupted inference output."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from geouno import artifacts, nuts_runner


@pytest.fixture
def chain_folder(tmp_path, monkeypatch):
    protocol = dict(samples=8, warmup=4, max_depth=7, target_accept=.9, chains=4)
    monkeypatch.setattr(nuts_runner, 'PAPER_PROTOCOL', protocol)
    entry = dict(observation_seed=610000, multiwell_opt17_case_sha256='case-hash')
    registry = SimpleNamespace(entry=lambda _: entry)
    monkeypatch.setattr(artifacts, 'Reservoirs', lambda _: registry)
    for chain in range(4):
        folder = tmp_path / f'chain_{chain}'
        folder.mkdir()
        samples = folder / 'latent_samples.npz'
        np.savez_compressed(samples, y=np.random.default_rng(chain).normal(size=(1, 8, 4096)))
        info = dict(format_version=1, case='test_01', chain=chain, seed=629000 + chain,
                    protocol={k: v for k, v in protocol.items() if k != 'chains'},
                    checkpoint_sha256=artifacts.manifest()['checkpoint_sha256'],
                    case_sha256='case-hash',
                    calibration_sha256=artifacts.sha256(artifacts.resource('calibration.json')),
                    samples_sha256=artifacts.sha256(samples))
        (folder / 'diagnostics.json').write_text(json.dumps(info))
    return tmp_path, registry


def test_valid_chain_identity(chain_folder):
    folder, registry = chain_folder
    y, info, _ = nuts_runner._read_chain('test_01', 2, folder / 'chain_2', registry)
    assert y.shape == (1, 8, 4096)
    assert info['seed'] == 629002


@pytest.mark.parametrize('field,value', [('case', 'test_02'), ('chain', 3), ('seed', 629001),
                                        ('checkpoint_sha256', 'wrong'), ('case_sha256', 'wrong'),
                                        ('calibration_sha256', 'wrong'), ('samples_sha256', 'wrong'),
                                        ('protocol', {})])
def test_merge_rejects_mixed_chain_identity(chain_folder, monkeypatch, field, value):
    folder, _ = chain_folder
    path = folder / 'chain_0/diagnostics.json'
    info = json.loads(path.read_text())
    info[field] = value
    path.write_text(json.dumps(info))
    monkeypatch.setattr(nuts_runner, 'convergence', lambda *_: pytest.fail('Invalid chains reached diagnostics'))
    with pytest.raises(ValueError, match=field):
        nuts_runner.merge('test_01', folder)


@pytest.mark.parametrize('damage', ['truncated', 'nonfinite'])
def test_chain_samples_must_be_complete_and_finite(chain_folder, damage):
    folder, registry = chain_folder
    path = folder / 'chain_0/latent_samples.npz'
    values = np.zeros((1, 7 if damage == 'truncated' else 8, 4096))
    if damage == 'nonfinite':
        values[0, 0, 0] = np.nan
    np.savez_compressed(path, y=values)
    info_path = folder / 'chain_0/diagnostics.json'
    info = json.loads(info_path.read_text())
    info['samples_sha256'] = artifacts.sha256(path)
    info_path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match='incomplete or non-finite'):
        nuts_runner._read_chain('test_01', 0, path.parent, registry)


def test_unidentified_legacy_chain_is_rejected(chain_folder):
    folder, registry = chain_folder
    path = folder / 'chain_0/diagnostics.json'
    info = json.loads(path.read_text())
    del info['seed']
    del info['format_version']
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match='format_version'):
        nuts_runner._read_chain('test_01', 0, path.parent, registry)


def test_duplicate_draws_rejected_even_if_repacked(chain_folder):
    folder, _ = chain_folder
    with np.load(folder / 'chain_0/latent_samples.npz') as original:
        path = folder / 'chain_1/latent_samples.npz'
        np.savez(path, y=original['y'])
    info_path = path.parent / 'diagnostics.json'
    info = json.loads(info_path.read_text())
    info['samples_sha256'] = artifacts.sha256(path)
    info_path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match='independently generated'):
        nuts_runner.merge('test_01', folder)


def test_balanced_forecast_uses_complete_chains_in_order():
    protocol = artifacts.read_json(artifacts.resource('source_data/pod512/nuts/protocol.json'))
    assert {k: protocol[k] for k in nuts_runner.PAPER_PROTOCOL} == nuts_runner.PAPER_PROTOCOL
    draws = np.arange(4 * 1024).reshape(4, 1024, 1)
    selected, indices = nuts_runner.balanced_draws(draws)
    expected = np.linspace(0, 1023, 64, dtype=int)
    np.testing.assert_array_equal(indices, expected)
    np.testing.assert_array_equal(selected.reshape(4, 64), 1024 * np.arange(4)[:, None] + expected)
    with pytest.raises(ValueError, match='enough draws'):
        nuts_runner.balanced_draws(draws[:, :32])


def test_missing_divergence_history_is_not_a_zero_count():
    pytest.importorskip('arviz')
    with pytest.raises(ValueError, match='divergence history'):
        nuts_runner.convergence(np.zeros((4, 8, 1)), [{'chains': [{}]}] * 4)


def test_original_calibration_allows_metadata_edits_only(tmp_path, monkeypatch):
    import hashlib

    values = dict(checkpoint_sha256='original', block_local_variance=[1], pressure_common_variance=[2],
                  field_variance=[3], qoi_variance=[4])
    encoded = json.dumps(values, sort_keys=True, separators=(',', ':')).encode()
    manifest = dict(checkpoint_sha256='public', source_checkpoint_sha256='original')
    calibration = values | manifest
    path = tmp_path / 'calibration.json'
    path.write_text(json.dumps(calibration))
    source = dict(checkpoint_sha256='original', calibration_sha256='old',
                  calibration_values_sha256=hashlib.sha256(encoded).hexdigest())
    (tmp_path / 'protocol.json').write_text(json.dumps(source))
    monkeypatch.setattr(artifacts, 'resource', lambda name: tmp_path / name.split('/')[-1])
    monkeypatch.setattr(artifacts, 'manifest', lambda: manifest)
    assert nuts_runner._calibration_matches('old', 'original')
    assert nuts_runner._calibration_matches(artifacts.sha256(path), 'public')
    assert not nuts_runner._calibration_matches('old', 'public')
    assert not nuts_runner._calibration_matches(artifacts.sha256(path), 'original')
    assert not nuts_runner._calibration_matches('other', 'original')
    for change in [dict(qoi_variance=[5]), dict(source_checkpoint_sha256='other'), dict(checkpoint_sha256='other')]:
        path.write_text(json.dumps(calibration | change))
        assert not nuts_runner._calibration_matches('old', 'original')


def test_pyro_chain_round_trip(tmp_path, monkeypatch):
    """Exercise the real Pyro diagnostic tensors through the writer and reader."""
    pytest.importorskip('pyro')
    import torch

    class Gaussian:
        dim = 4096
        calls = 0

        def tensor(self, value):
            return torch.as_tensor(value, dtype=torch.float64)

        def potential(self, xi):
            self.calls += 1
            return xi.square().sum() / 2

    case = tmp_path / 'case.npz'
    case.write_bytes(b'synthetic')
    entry = dict(observation_seed=610000, multiwell_opt17_case_sha256=artifacts.sha256(case))
    registry = SimpleNamespace(entry=lambda _: entry, case_path=lambda _: case)
    monkeypatch.setattr(artifacts, 'Reservoirs', lambda _: registry)
    monkeypatch.setattr(nuts_runner, 'problem_for', lambda *_: (Gaussian(), None))
    protocol = dict(samples=8, warmup=8, max_depth=2, target_accept=.9, chains=4)
    monkeypatch.setattr(nuts_runner, 'PAPER_PROTOCOL', protocol)
    nuts_runner.run_chain('test_01', 3, tmp_path, backend=SimpleNamespace(device='cpu'), log=lambda _: None)
    draws, info, _ = nuts_runner._read_chain('test_01', 3, tmp_path, registry)
    assert draws.shape == (1, 8, 4096)
    assert info['seed'] == 629003
    assert len(info['trace']) == 16
    assert info['potential_evaluations'] == sum(r['potential_evaluations'] for r in info['trace'])
    assert len(info['chains'][0]['y']['n_eff']) == len(info['chains'][0]['y']['r_hat']) == 4096


def test_near_well_rmse_uses_pointwise_errors_on_correct_support():
    weights = np.zeros((2, 160, 128))
    weights[0, 16, :2] = .5
    weights[1, 143, -1] = 1
    mean = np.zeros((2, 128, 128), dtype=np.float32)
    mean[0, 0, :2] = [-3, 3]
    mean[1, -1, -1] = 2
    mean[:, 20, 20] = 1000
    result = nuts_runner._near_well_rmse(dict(field_mean=mean, truth_fields=np.zeros_like(mean)), weights)
    assert result == dict(temperature_near_producer_RMSE_K=3., pressure_near_injector_RMSE_MPa=2.)
