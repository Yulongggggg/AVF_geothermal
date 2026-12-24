"""Monitoring geometry, noise and the registered protocol (no artifacts needed)."""
import hashlib
import json

import numpy as np

from geouno.artifacts import resource
from geouno.monitoring import (FAMILIES, MULTIWELL_BUDGETS, candidate_points, configuration, configurations,
                               design_indices, geometry, masks, point_noise, prepare_case)
from geouno.monitoring.protocol import registered_geometries


def digest(data):
    """Fingerprint of the corresponding records in the registered monitoring protocol."""
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def test_configurations_match_frozen_protocol():
    configs = configurations()
    assert digest(configs) == '8635e155eaa15ea5e1b6c8c24f5e679e2b3f28809994d158c8e8fddd2f06b9d4'
    assert len(configs) == len({c['key'] for c in configs}) == 64
    assert sum(c.get('test_limit', 24) for c in configs) == 1464
    assert {c['key'] for c in configs if not c['channels']} == {f'{f}_opt9_k' for f in FAMILIES}
    assert {c['test_limit'] for c in configs if c['kind'] == 'noise'} == {6}
    counts = sorted(c['n'] for c in configs if c['family'] == 'multiwell'
                    and c['rule'] == 'optimized' and c['kind'].startswith('budget'))
    assert tuple(counts) == MULTIWELL_BUDGETS == (2, 3, 4, 5, 6, 7, 8, 9, 13, 17, 25, 33)


def test_geometries_match_frozen_protocol_for_all_reservoirs():
    packaged = registered_geometries()
    assert digest(packaged) == 'c1b340429bc46a668bade25ea4dc5001a5bf342f148e62241bf08a72ef70adb1'
    assert len(packaged) == 28
    for label, families in packaged.items():
        wells = np.array([p[1:] for p in families['vertical'][:2]], dtype=float)
        for family in FAMILIES:
            points, _ = geometry(wells, family)
            stored = families[family]
            assert [p[0] for p in points] == [p[0] for p in stored], (label, family)
            np.testing.assert_allclose([p[1:] for p in points], [p[1:] for p in stored], rtol=0, atol=1e-9)


def test_candidate_sets_respect_domain_and_spacing():
    wells = np.array([[0., -250.], [100., 200.]])
    sizes = {}
    for family in FAMILIES:
        points, _ = geometry(wells, family)
        xy = np.array([p[1:] for p in points])
        assert np.abs(xy).max() <= 400
        assert np.allclose(xy[:2], wells)
        sizes[family] = len(points)
    assert sizes == {'multiwell': 385, 'vertical': 99, 'inclined': 99}
    assert len({tuple(p[1:]) for p in candidate_points(100., 200.)}) == 385


def test_point_noise_is_keyed_by_location():
    points = [('a', 10., 20.), ('b', -30., 40.), ('c', 50., -60.)]
    full = point_noise(points, (11,), 610000, '0', 'monitoring')
    subset = point_noise(points[::-1][:2], (11,), 610000, '0', 'monitoring')
    assert np.array_equal(full[:, 2], subset[:, 0]) and np.array_equal(full[:, 1], subset[:, 1])
    assert not np.array_equal(point_noise(points, (11,), 610001, '0', 'monitoring'), full)


def test_masks_are_normalized_six_metre_blocks():
    w = masks([('a', 0., -250.), ('b', 100., 100.)])
    assert w.shape == (2, 160, 128) and np.allclose(w.sum((1, 2)), 1)
    k = masks([('a', 0., -250.)], geology=True)
    assert k.shape == (1, 128, 128) and np.isclose(k.sum(), 1)


def test_frozen_design_is_nested_and_starts_at_the_wells():
    design = json.loads(resource('design.json').read_text())
    for name in ('calibration.json', 'release_manifest.json'):
        identity = json.loads(resource(name).read_text())
        assert design['checkpoint_sha256'] == identity['checkpoint_sha256']
        assert design['source_checkpoint_sha256'] == identity['source_checkpoint_sha256']
    assert design['source_checkpoint_sha256'] == '8c7913b608e76afd696606f92837c7baa331c76a15680275ab3cee8015fcddea'
    assert design['validation_only']
    assert set(design['cache_hashes']) == {
        f'design_prior/{family}/pilot_{i:02d}.npz' for family in FAMILIES for i in range(1, 5)}
    assert digest(design['histories']) == '69b60ad3df9fc5abec85950b78d668c5131a338c110a93a717c71404a9d35dd5'
    assert design_indices(design, configuration('multiwell_opt17')) == [
        0, 1, 289, 45, 47, 42, 175, 21, 61, 145, 22, 177, 5, 147, 29, 361, 196]
    for key, history in design['histories'].items():
        assert [h['n'] for h in history] == list(range(2, 34)), key
        for a, b in zip(history, history[1:]):
            assert b['indices'][:-1] == a['indices'] and b['indices'][:2] == [0, 1]
            assert b['normalized_future_variance'] <= a['normalized_future_variance']


def test_noise_subset_and_extension_preserve_shared_observations():
    base = dict(scenario='synthetic', case_id='synthetic', truth=np.zeros((11, 2, 160, 128)),
                logk_truth=np.zeros((128, 128)), qoi_weights=None, prior_mean=None)
    design = json.loads(resource('design.json').read_text())

    def prepare(name):
        return prepare_case(base, configuration('multiwell_opt' + name), design, 610000, 'test_01')

    full, subset, quiet = prepare('9'), prepare('8'), prepare('9_Tpk_noise0.2')
    np.testing.assert_array_equal(subset['observed'], full['observed'][:, :, :8])
    np.testing.assert_array_equal(subset['k_observed'], full['k_observed'][:8])
    np.testing.assert_array_equal(quiet['observed'][:, 1], full['observed'][:, 1])
    np.testing.assert_array_equal(quiet['k_observed'], full['k_observed'])
    np.testing.assert_allclose(quiet['observed'][:, 0], full['observed'][:, 0] * .2)
