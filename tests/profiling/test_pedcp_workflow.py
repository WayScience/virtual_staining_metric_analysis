"""Config-driven downstream work uses completed catalogs, not source mounts."""
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from degradation import test_backend as backend_fixtures

from utils.degradation.cli import main as degrade_main
from utils.degradation.degrade import degrade_collection
from utils.degradation.transforms import gaussian_pilot_specs, gaussian_spec
from utils.fov_ingestion.collection import MicroscopyCollection
from utils.fov_ingestion.ingest import ingest
from utils.pedcp_workflow import WorkflowPaths, discover_blur_variants
from utils.profiling.cli import main as profile_main
from utils.project_config import load_project_config

from . import test_profiling_pilot as pilot_fixtures

inputs = backend_fixtures.inputs
reference = backend_fixtures.reference
collections = pilot_fixtures.collections


@pytest.fixture
def workflow(tmp_path):
    directory = tmp_path / 'config'
    directory.mkdir()
    config = directory / 'project.yaml'
    config.write_text('''paths:
  metadata_root: ../missing-metadata
  large_output_root: ../artifacts
pedcp:
  image_root: ../unmounted-images
  outline_root: ../unmounted-outlines
  workers: 19
  preview_count: 0
  preview_seed: 7
''')
    return config, WorkflowPaths(load_project_config(config))


@pytest.fixture
def configured_reference(workflow, collections):
    config, paths = workflow
    ref, _ = collections
    paths.reference.parent.mkdir(parents=True)
    ref.root.rename(paths.reference)
    return config, paths, MicroscopyCollection(paths.reference)


@pytest.fixture
def pilot(tmp_path, reference):
    root = tmp_path / 'pilot'
    variants = []
    # Directory order deliberately opposes low/mid/high; names carry no semantics.
    for (level, transform), name in zip(gaussian_pilot_specs(), ('zebra', 'middle', 'ant')):
        original = root / f'{level}_{transform.variant_id}'
        degrade_collection(reference, original, transform)
        original.rename(root / name)
        variants.append(MicroscopyCollection(root / name))
    return root, variants


def test_workflow_paths_relative_roots_without_source_directories(tmp_path, workflow):
    _, paths = workflow
    root = tmp_path / 'artifacts' / 'pedcp90'
    assert paths.config.metadata_root == tmp_path / 'missing-metadata'
    assert paths.config.image_root == tmp_path / 'unmounted-images'
    assert paths.config.outline_root == tmp_path / 'unmounted-outlines'
    expected = {
        'reference': root / 'reference',
        'blur': root / 'degradation' / 'blur',
        'morphem_profiles': root / 'profiling' / 'morphem_blur_pilot',
        'cp_profiles': root / 'profiling' / 'cp_blur_pilot',
        'morphem_embedding': root / 'profiling' / 'morphem_blur_balanced_all_cell_types',
        'morphem_per_channel': root / 'profiling' / 'morphem_blur_per_channel',
        'cp_embedding': root / 'profiling' / 'cp_blur_pilot' / 'analysis_embedding',
        'cp_per_channel': root / 'profiling' / 'cp_blur_pilot' / 'analysis_embedding_per_channel',
        'cp_single_cell': root / 'profiling' / 'cp_blur_pilot' / 'analysis_single_cell_knn_pilot',
    }
    assert {name: getattr(paths, name) for name in expected} == expected
    assert not any(path.exists() for path in (
        paths.config.metadata_root, paths.config.image_root, paths.config.outline_root,
        paths.config.large_output_root,
    ))


def test_discovery_uses_descriptors_and_preserves_generic_channels(reference, pilot):
    root, variants = pilot
    degrade_collection(reference, root / 'unrelated', gaussian_spec(1))
    (root / '.staging').mkdir()
    (root / '.staging' / '_SUCCESS').touch()
    (root / 'unfinished').mkdir()
    # Neither a renamed directory nor non-Illum channel names require aliases.
    found = discover_blur_variants(reference.root, root, channels=['DNA'])
    assert [item.root for item in found] == [item.root for item in variants]
    assert [item.spec['transform']['parameters'] for item in found] == [
        transform.parameters for _, transform in gaussian_pilot_specs()
    ]


@pytest.mark.parametrize('missing_root', [False, True])
def test_discovery_reports_missing_levels(tmp_path, reference, pilot, missing_root):
    root, variants = pilot
    if missing_root:
        root = tmp_path / 'never-generated'
    else:
        (variants[1].root / '_SUCCESS').unlink()
    with pytest.raises(ValueError, match='mid: expected one completed variant, found 0') as error:
        discover_blur_variants(reference, root)
    assert '--variants' in str(error.value)
    assert root.exists() is not missing_root


def test_discovery_rejects_ambiguous_semantics_across_software_versions(reference, pilot):
    root, _ = pilot
    _, low = gaussian_pilot_specs()[0]
    alternate = replace(low, software={'scipy': 'another-version'})
    assert alternate.variant_id != low.variant_id
    degrade_collection(reference, root / 'duplicate', alternate)
    with pytest.raises(ValueError, match='low: expected one completed variant, found 2'):
        discover_blur_variants(reference, root)


def test_discovery_rejects_stale_reference_candidates(tmp_path, inputs, reference, pilot):
    root, variants = pilot
    (variants[1].root / '_SUCCESS').unlink()
    frame, outlines = inputs
    other = tmp_path / 'other-reference'
    ingest(frame.assign(cell_type='changed'), outlines, other, dataset_id='test',
           pixel_size_um=.593)
    _, transform = gaussian_pilot_specs()[1]
    degrade_collection(other, root / 'stale-mid', transform)
    with pytest.raises(ValueError, match='different reference fingerprint') as error:
        discover_blur_variants(reference, root)
    assert 'mid: expected one completed variant, found 0' in str(error.value)
    assert 'stale-mid' in str(error.value)


def test_discovery_rejects_unavailable_requested_channels(reference, pilot):
    root, _ = pilot
    with pytest.raises(ValueError, match="missing channels.*IllumDNA"):
        discover_blur_variants(reference, root, channels=['IllumDNA'])


@pytest.mark.parametrize('override', [False, True])
def test_degradation_cli_relative_config_dry_run(
    tmp_path, configured_reference, monkeypatch, capsys, override,
):
    config, paths, ref = configured_reference
    caller = tmp_path / 'caller'
    caller.mkdir()
    monkeypatch.chdir(caller)
    args = ['--config', os.path.relpath(config, caller), '--dry-run', '--limit', '1']
    destination = paths.blur
    if override:
        ref.root.rename(tmp_path / 'override-reference')
        destination = caller / 'override-blur'
        args += ['--reference', '../override-reference', '--output-root', 'override-blur',
                 '--channels', 'IllumMito', '--sigmas', '1']
    before = set(tmp_path.rglob('*'))
    degrade_main(args)
    output = capsys.readouterr().out
    assert str(destination if not override else Path('override-blur')) in output
    assert output.count('->') == (1 if override else 3)
    assert set(tmp_path.rglob('*')) == before
    assert not destination.exists()


@pytest.mark.parametrize('command', ['cp', 'morphem'])
def test_profiling_cli_empty_variants_relative_config_and_no_dry_run_outputs(
    tmp_path, configured_reference, monkeypatch, capsys, command,
):
    config, paths, _ = configured_reference
    caller = tmp_path / 'caller'
    caller.mkdir()
    monkeypatch.chdir(caller)
    before = set(tmp_path.rglob('*'))
    profile_main([command, '--config', os.path.relpath(config, caller), '--variants',
                  '--dry-run'])
    output = capsys.readouterr().out
    spec = json.loads(output[output.index('{\n'):])
    assert len(spec['sources']) == 1
    assert spec['sources'][0]['variant_id'] == 'reference'
    assert spec['channels'] == ['IllumDNA', 'IllumMito']
    expected = paths.cp_profiles if command == 'cp' else paths.morphem_profiles
    assert spec['sources'][0]['uri'] == os.path.relpath(paths.reference, expected)
    assert set(tmp_path.rglob('*')) == before
    assert not paths.blur.exists() and not expected.exists()


def test_profiling_cli_explicit_overrides_bypass_discovery(
    tmp_path, workflow, collections, monkeypatch, capsys,
):
    config, paths = workflow
    ref, variant = collections
    monkeypatch.chdir(tmp_path)
    before = set(tmp_path.rglob('*'))
    profile_main(['cp', '--config', str(config.relative_to(tmp_path)),
                  '--reference', str(ref.root.relative_to(tmp_path)),
                  '--variants', str(variant.root.relative_to(tmp_path)),
                  '--output', 'explicit-profile', '--channels', 'IllumMito', '--dry-run'])
    output = capsys.readouterr().out
    spec = json.loads(output[output.index('{\n'):])
    assert spec['channels'] == ['IllumMito']
    assert [source['fingerprint'] for source in spec['sources']] == [
        ref.fingerprint, variant.fingerprint,
    ]
    assert spec['sources'][0]['uri'] == '../reference'
    assert not paths.reference.exists() and not paths.blur.exists()
    assert set(tmp_path.rglob('*')) == before


def test_fully_explicit_profiling_cli_keeps_alternate_channel_and_stratum_names(
    tmp_path, reference, monkeypatch, capsys,
):
    # No project YAML in this CWD; generic APIs still accept DNA and cell_type.
    monkeypatch.chdir(tmp_path)
    before = set(tmp_path.rglob('*'))
    profile_main(['cp', '--reference', str(reference.root), '--variants',
                  '--output', 'generic-profile', '--channels', 'DNA', '--strata', 'cell_type',
                  '--max-instances-per-stratum', '1', '--crop-size', '16', '--dry-run'])
    output = capsys.readouterr().out
    spec = json.loads(output[output.index('{\n'):])
    assert spec['channels'] == ['DNA']
    assert spec['sampling']['policy']['strata'] == ['cell_type']
    assert len(spec['sources']) == 1
    assert set(tmp_path.rglob('*')) == before


def test_configured_cp_intensity_cli_discovers_ordered_corrected_variants(
    tmp_path, configured_reference, monkeypatch,
):
    config, paths, _ref = configured_reference
    caller = tmp_path / 'caller'
    caller.mkdir()
    monkeypatch.chdir(caller)
    degrade_main(['--config', os.path.relpath(config, caller)])
    variants = []
    for (level, transform), name in zip(gaussian_pilot_specs(), ('zebra', 'middle', 'ant')):
        destination = paths.blur / name
        (paths.blur / f'{level}_{transform.variant_id}').rename(destination)
        variants.append(MicroscopyCollection(destination))
        registry = variants[-1].images.query('role == "intensity"')
        assert set(registry.channel) == {'IllumDNA', 'IllumMito'}
        assert registry.illumination_method.eq('subtract').all()
    repo = Path(__file__).resolve().parents[2]
    completed = subprocess.run([
        sys.executable, '-m', 'utils.profiling', 'cp',
        '--config', os.path.relpath(config, caller), '--limit', '1',
        '--channels', 'IllumDNA', '--families', 'intensity', '--compartments', 'nuclei',
        '--crop-size', '16', '--max-instances-per-stratum', '1',
    ], cwd=caller, env={**os.environ, 'PYTHONPATH': str(repo),
                       'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'},
        capture_output=True, text=True, check=True)
    assert '4 sources' in completed.stdout
    assert (paths.cp_profiles / '_SUCCESS').is_file()
    spec = json.loads((paths.cp_profiles / 'run.json').read_text())
    assert [source['variant_id'] for source in spec['sources']] == [
        'reference', *(variant.spec['variant_id'] for variant in variants),
    ]
    assert spec['channels'] == ['IllumDNA']
    assert spec['sampling']['policy']['strata'] == ['cell_line', 'seeding_density', 'plate']
    manifest = pd.read_parquet(paths.cp_profiles / 'manifest.parquet')
    assert len(manifest) == 4 and manifest.n_rows.eq(1).all()
    rows = pd.concat([pd.read_parquet(paths.cp_profiles / uri) for uri in manifest.feature_uri])
    assert set(rows.channel) == {'IllumDNA'}
    assert set(rows.variant_id) == {'reference', *(v.spec['variant_id'] for v in variants)}
    assert not paths.config.image_root.exists() and not paths.config.outline_root.exists()
    assert not paths.config.metadata_root.exists()


@pytest.mark.parametrize('launcher', [
    '1.image_degradation_simulation/run_degradation_pilot.sh',
    '2.degradation_profiling/profile_blur_pilot.sh',
    '2.degradation_profiling/profile_blur_cp.sh',
])
def test_launchers_preserve_caller_config_and_trailing_overrides(
    tmp_path, configured_reference, launcher,
):
    config, paths, _ = configured_reference
    caller = tmp_path / 'caller'
    caller.mkdir()
    repo = Path(__file__).resolve().parents[2]
    args = ['bash', str(repo / launcher), '--config', os.path.relpath(config, caller),
            '--channels', 'IllumDNA', '--limit', '1', '--dry-run']
    if 'profile_blur' in launcher:
        args += ['--variants']
    before = set(tmp_path.rglob('*'))
    completed = subprocess.run(args, cwd=caller,
                               env={**os.environ, 'PYTHON': sys.executable},
                               capture_output=True, text=True, check=True)
    assert 'IllumDNA' in completed.stdout
    assert set(tmp_path.rglob('*')) == before
    assert not paths.blur.exists()
