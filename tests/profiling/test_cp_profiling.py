import json

import numpy as np
import pandas as pd
import pytest

from utils.profiling.cp_measure import CPMeasureProfiler, compact_labels
from utils.profiling.crops import CropPolicy
from utils.profiling.runner import profile_collections
from utils.profiling.sampling import SamplingPolicy, sample_anchors

from . import test_profiling_pilot as fixture_module
from .test_profiling_pilot import PatchProfiler

collections = fixture_module.collections


def test_balanced_sampling_and_order_independence():
    rows = []
    for fid, n in [('dense', 1000), ('sparse', 60), ('other', 3)]:
        for i in range(n):
            rows.append({'fov_id': fid, 'object_id': f'{fid}_{i}', 'eligible': True, 'exclusion_reason': ''})
    anchors = pd.DataFrame(rows)
    metadata = pd.DataFrame({'fov_id': ['dense', 'sparse', 'other'], 'cell_line': ['A', 'A', 'B'],
                             'seeding_density': [1, 1, 1], 'plate': ['P', 'P', 'P']})
    policy = SamplingPolicy(100)
    a = sample_anchors(anchors, metadata, policy)
    b = sample_anchors(anchors.sample(frac=1, random_state=9), metadata.iloc[::-1], policy)
    pd.testing.assert_frame_equal(a, b)
    assert a.loc[a.selected].groupby('fov_id').size().to_dict() == {'dense': 50, 'sparse': 50, 'other': 3}
    exhausted = sample_anchors(anchors, metadata, SamplingPolicy(160))
    assert exhausted.loc[exhausted.selected].groupby('fov_id').size().to_dict() == {'dense': 100, 'sparse': 60, 'other': 3}
    with pytest.raises(ValueError, match='Missing'):
        sample_anchors(anchors, metadata.drop(columns='plate'), policy)
    with pytest.raises(ValueError, match='Missing stratum'):
        sample_anchors(anchors, metadata.assign(plate=None), policy)


def test_explicit_alternate_sampling_strata():
    anchors = pd.DataFrame({'fov_id': ['a', 'b'], 'object_id': ['n1', 'n2'],
                            'eligible': [True, True], 'exclusion_reason': ['', '']})
    metadata = pd.DataFrame({'fov_id': ['a', 'b'], 'cell_type': ['A', 'B']})
    policy = SamplingPolicy(1, strata=('cell_type',))
    plan = sample_anchors(anchors, metadata, policy)
    assert plan.selected.all()
    assert plan.stratum_id.nunique() == 2
    assert policy.descriptor()['strata'] == ['cell_type']


def test_explicit_label_alignment():
    mask = np.array([[0, 90, 90], [7, 7, 4000000000]], dtype=np.uint32)
    np.testing.assert_array_equal(compact_labels(mask, [90, 7]), [[0, 1, 1], [2, 2, 0]])
    with pytest.raises(ValueError, match='absent'):
        compact_labels(mask, [8])


def test_full_suite_pairing_sampling_resume_and_reuse(tmp_path, collections):
    ref, variant = collections
    profiler = CPMeasureProfiler()
    out = tmp_path/'cp'
    result = profile_collections(ref, [variant], out, profiler, crop_policy=CropPolicy(16),
                                 sampling_policy=SamplingPolicy(1), batch_size=1)
    # One selected nucleus, one matched cell; geometry + two channels + one pair.
    assert result.n_rows.sum() == 16
    plan = pd.read_parquet(out/'sampling_plan.parquet')
    assert plan.selected.sum() == 1
    catalog = pd.read_parquet(out/'feature_catalog.parquet')
    assert len(catalog) == 282
    assert set(catalog.family) == {'sizeshape', 'zernike', 'feret', 'radial_distribution',
        'radial_zernikes', 'intensity', 'texture', 'granularity', 'costes', 'pearson', 'manders_fold', 'rwc', 'overlap'}
    frames = [pd.read_parquet(out/r.feature_uri) for r in result.itertuples()]
    data = pd.concat(frames, ignore_index=True)
    assert set(data.compartment) == {'nuclei', 'cells'}
    assert data.crop_id.isna().all()
    assert set(data.channels.map(len)) == {0, 1, 2}
    selected = set(plan.loc[plan.selected, 'object_id'])
    assert set(data.loc[data.compartment.eq('nuclei'), 'object_id']) == selected
    for scope, n in [('geometry', 0), ('single_channel', 1), ('channel_pair', 2)]:
        indices = catalog.loc[catalog.scope.eq(scope), 'feature_index']
        rows = data.loc[data.channels.map(len).eq(n)]
        values = np.stack(rows.features)
        assert np.isnan(np.delete(values, indices, axis=1)).all()
        assert np.isfinite(values[:, indices]).any()
        if scope == 'geometry':
            original = np.stack(rows.loc[rows.variant_id.eq('reference'), 'features'])
            degraded = np.stack(rows.loc[~rows.variant_id.eq('reference'), 'features'])
            np.testing.assert_equal(original, degraded)
    again = profile_collections(ref, [variant], out, profiler, crop_policy=CropPolicy(16),
                                sampling_policy=SamplingPolicy(1), batch_size=1)
    assert again.resumed.all()
    patch_out = tmp_path/'patch'
    p = profile_collections(ref, [variant], patch_out, PatchProfiler(), crop_policy=CropPolicy(16),
                            sampling_plan=out/'sampling_plan.parquet')
    assert p.n_rows.sum() == 4
    assert set(pd.read_parquet(patch_out/'anchors.parquet').query('eligible').object_id) == selected
    with pytest.raises(AssertionError):
        profile_collections(ref, [], tmp_path/'badplan', PatchProfiler(), crop_policy=CropPolicy(18),
                            sampling_plan=out/'sampling_plan.parquet')


def test_cp_matches_direct_bulk_api_for_selected_instances(tmp_path, collections):
    from cp_measure.bulk import get_core_measurements
    ref, _ = collections
    out = tmp_path/'intensity'
    result = profile_collections(ref, [], out, CPMeasureProfiler(families=['intensity'], compartments=['nuclei']),
                                 crop_policy=CropPolicy(16))
    spec = json.loads((out/'run.json').read_text())
    names = spec['profiler']['feature_names']
    for r in result.itertuples():
        table = pd.read_parquet(out/r.feature_uri)
        planes = ref.read_fov(r.fov_id)
        objects, _ = ref.object_tables(r.fov_id)
        for obs in table.itertuples():
            label = int(objects.set_index('object_id').loc[obs.object_id, 'label'])
            mask = (planes['labels', 'nuclei'] == label).astype(np.int32)
            expected = get_core_measurements(legacy=True, sanitize=False)['intensity'](mask, planes['intensity', obs.channel].astype(float)/65535.)
            np.testing.assert_allclose(obs.features, [expected[name.split('::')[1]][0] for name in names], rtol=1e-6, equal_nan=True)


def test_cp_cli(tmp_path, collections):
    import subprocess
    import sys
    ref, _ = collections
    out = tmp_path/'cli_cp'
    completed = subprocess.run([sys.executable, '-m', 'utils.profiling', 'cp', '--reference', str(ref.root),
        '--variants', '--output', str(out), '--crop-size', '16', '--families', 'intensity', '--max-instances-per-stratum', '1'],
        capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    assert (out/'_SUCCESS').exists()


def test_blank_tiny_objects_and_named_reader(tmp_path, collections):
    from utils.profiling.api import FOVContext
    from utils.profiling.compare import iter_comparisons
    from utils.profiling.cp_measure import _overlap_with_undefined
    from utils.profiling.tables import iter_cp_profiles
    mask = np.zeros((64, 64), np.int32)
    mask[30, 30] = 1
    objects = pd.DataFrame([{'object_id': 'n1', 'compartment': 'nuclei', 'label': 1}])
    anchors = pd.DataFrame([{'object_id': 'n1', 'matched_cell_id': None, 'eligible': True}])
    ctx = FOVContext('tiny', {'a': np.zeros(mask.shape), 'b': np.zeros(mask.shape)}, pd.DataFrame(),
                     {'nuclei': mask}, objects, pd.DataFrame(), anchors)
    with pytest.warns(RuntimeWarning):
        batches = list(CPMeasureProfiler(compartments=['nuclei']).profile_fov(ctx, 4))
    assert len(batches) == 4
    assert not any(np.isinf(b.values).any() for b in batches)
    assert all(np.isnan(x).all() for x in _overlap_with_undefined(mask*0., mask*0., mask).values())
    ref, _ = collections
    out = tmp_path/'named'
    profile_collections(ref, [], out, CPMeasureProfiler(families=['intensity']), crop_policy=CropPolicy(16))
    frames = list(iter_cp_profiles(out, compartment='nuclei', variant_id='reference'))
    assert sum(map(len, frames)) == 4
    assert all('intensity::Intensity_MeanIntensity' in f for f in frames)
    assert list(iter_cp_profiles(out, scope='geometry')) == []
    with pytest.raises(ValueError, match='mix units'):
        list(iter_comparisons(out))


def test_all_core_features_preserve_full_fov_values_when_subsampled():
    from cp_measure.bulk import get_core_measurements
    mask = np.zeros((128, 128), np.int32)
    mask[16:45, 18:47] = 1
    mask[75:110, 70:111] = 2
    image = np.random.default_rng(8).uniform(.05, .9, mask.shape)
    for name, fn in get_core_measurements(sanitize=False, legacy=True).items():
        full = fn(mask, image)
        selected = fn((mask == 2).astype(np.int32), image)
        for feature in full:
            np.testing.assert_allclose(full[feature][1], selected[feature][0], rtol=1e-5,
                                       atol=1e-7, equal_nan=True, err_msg=f'{name}/{feature}')
