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

from utils.degradation.degrade import degrade_collection
from utils.degradation.transforms import degradation_specs, gaussian_spec, gaussian_specs
from utils.fov_ingestion.collection import MicroscopyCollection
from utils.fov_ingestion.ingest import ingest
from utils.pedcp_workflow import (
    WorkflowPaths,
    discover_blur_variants,
    discover_degradation_variants,
)
from utils.profiling.cli import main as profile_main
from utils.profiling.crops import CropPolicy
from utils.profiling.pipeline import run, select_fovs
from utils.project_config import load_project_config

from . import test_profiling_pilot as pilot_fixtures

inputs = backend_fixtures.inputs
reference = backend_fixtures.reference
collections = pilot_fixtures.collections
HISTORICAL_BLURS = [gaussian_specs()[i] for i in (0, 2, 5)]


@pytest.fixture
def workflow(tmp_path):
    directory = tmp_path / "config"
    directory.mkdir()
    config = directory / "project.yaml"
    config.write_text("""paths:
  metadata_root: ../missing-metadata
  large_output_root: ../artifacts
pedcp:
  image_root: ../unmounted-images
  outline_root: ../unmounted-outlines
  workers: 19
  preview_count: 0
  preview_seed: 7
""")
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
    root = tmp_path / "pilot"
    variants = []
    # Directory order deliberately opposes low/mid/high; names carry no semantics.
    for (level, transform), name in zip(HISTORICAL_BLURS, ("zebra", "middle", "ant")):
        original = root / f"{level}_{transform.variant_id}"
        degrade_collection(reference, original, transform)
        original.rename(root / name)
        variants.append(MicroscopyCollection(root / name))
    return root, variants


def test_workflow_paths_relative_roots_without_source_directories(tmp_path, workflow):
    _, paths = workflow
    root = tmp_path / "artifacts" / "pedcp90"
    assert paths.config.metadata_root == tmp_path / "missing-metadata"
    assert paths.config.image_root == tmp_path / "unmounted-images"
    assert paths.config.outline_root == tmp_path / "unmounted-outlines"
    expected = {
        "reference": root / "reference",
        "blur": root / "degradation" / "blur",
        "profiling": root / "profiling" / "production",
        "morphem_profiles": root / "profiling" / "production" / "morphem",
        "cp_profiles": root / "profiling" / "production" / "cp",
        "morphem_embedding": root / "profiling" / "morphem_blur_balanced_all_cell_types",
        "morphem_per_channel": root / "profiling" / "morphem_blur_per_channel",
        "cp_embedding": root / "profiling" / "cp_blur_pilot" / "analysis_embedding",
        "cp_per_channel": root / "profiling" / "cp_blur_pilot" / "analysis_embedding_per_channel",
        "cp_single_cell": root / "profiling" / "cp_blur_pilot" / "analysis_single_cell_knn_pilot",
    }
    assert {name: getattr(paths, name) for name in expected} == expected
    assert not any(
        path.exists()
        for path in (
            paths.config.metadata_root,
            paths.config.image_root,
            paths.config.outline_root,
            paths.config.large_output_root,
        )
    )


def test_discovery_uses_descriptors_and_preserves_generic_channels(reference, pilot):
    root, variants = pilot
    degrade_collection(reference, root / "unrelated", gaussian_spec(1))
    (root / ".staging").mkdir()
    (root / ".staging" / "_SUCCESS").touch()
    (root / "unfinished").mkdir()
    # Neither a renamed directory nor non-Illum channel names require aliases.
    found = discover_blur_variants(reference.root, root, channels=["DNA"])
    assert [item.root for item in found] == [item.root for item in variants]
    assert [item.spec["transform"]["parameters"] for item in found] == [
        transform.parameters for _, transform in HISTORICAL_BLURS
    ]


@pytest.mark.parametrize("missing_root", [False, True])
def test_discovery_reports_missing_levels(tmp_path, reference, pilot, missing_root):
    root, variants = pilot
    if missing_root:
        root = tmp_path / "never-generated"
    else:
        (variants[1].root / "_SUCCESS").unlink()
    with pytest.raises(ValueError, match="mid: expected one completed variant, found 0"):
        discover_blur_variants(reference, root)
    assert root.exists() is not missing_root


def test_discovery_rejects_ambiguous_semantics_across_software_versions(reference, pilot):
    root, _ = pilot
    _, low = HISTORICAL_BLURS[0]
    alternate = replace(low, software={"scipy": "another-version"})
    assert alternate.variant_id != low.variant_id
    degrade_collection(reference, root / "duplicate", alternate)
    with pytest.raises(ValueError, match="low: expected one completed variant, found 2"):
        discover_blur_variants(reference, root)


def test_discovery_rejects_stale_reference_candidates(tmp_path, inputs, reference, pilot):
    root, variants = pilot
    (variants[1].root / "_SUCCESS").unlink()
    frame, outlines = inputs
    other = tmp_path / "other-reference"
    ingest(
        frame.assign(cell_type="changed"), outlines, other, dataset_id="test", pixel_size_um=0.593
    )
    _, transform = HISTORICAL_BLURS[1]
    degrade_collection(other, root / "stale-mid", transform)
    with pytest.raises(ValueError, match="different reference fingerprint") as error:
        discover_blur_variants(reference, root)
    assert "mid: expected one completed variant, found 0" in str(error.value)
    assert "stale-mid" in str(error.value)


def test_discovery_rejects_unavailable_requested_channels(reference, pilot):
    root, _ = pilot
    with pytest.raises(ValueError, match="missing channels.*IllumDNA"):
        discover_blur_variants(reference, root, channels=["IllumDNA"])


def test_production_family_discovery_and_order(tmp_path, reference):
    root = tmp_path / "production"
    for level, transform in degradation_specs():
        if transform.name in ("gaussian_blur", "erode"):
            degrade_collection(reference, root / transform.name / level, transform)
    found = discover_degradation_variants(reference, root, ["erode", "gaussian_blur"])
    assert [c.spec["transform"]["name"] for _, c in found] == ["gaussian_blur"] * 6 + ["erode"] * 6
    assert len(discover_degradation_variants(reference, root, ["gaussian_blur"])) == 6
    for families in ([], ["unknown"], ["erode", "erode"]):
        with pytest.raises(ValueError, match="distinct production families"):
            discover_degradation_variants(reference, root, families)
    with pytest.raises((ValueError, FileNotFoundError)):
        discover_degradation_variants(reference, root)
    (root / "erode" / "extreme" / "_SUCCESS").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        discover_degradation_variants(reference, root, ["erode"])


@pytest.mark.parametrize("profilers", [("morphem", "cp"), ("cp",), ("morphem",)])
def test_pipeline_shared_plan_resume_and_preflight(tmp_path, collections, profilers):
    ref, variant = collections
    output = tmp_path / "profiles"
    adapters = dict.fromkeys(profilers, pilot_fixtures.PatchProfiler())
    kwargs = {"crop_policy": CropPolicy(16), "no_report": True}
    before = set(tmp_path.rglob("*"))
    preview = run(ref, [variant], output, adapters, dry_run=True, **kwargs)
    assert set(tmp_path.rglob("*")) == before
    assert len({spec["sampling"]["plan_digest"] for spec in preview["profiles"].values()}) == 1
    result = run(ref, [variant], output, adapters, **kwargs)
    shared = pd.read_parquet(output / "sampling_plan.parquet")
    assert shared.selected.sum() == 2
    assert preview["cohort"]["selection"]["max_per_stratum"] == 50
    for name in adapters:
        pd.testing.assert_frame_equal(
            shared, pd.read_parquet(output / name / "sampling_plan.parquet")
        )
        assert json.loads((output / name / "run.json").read_text()) == preview["profiles"][name]
        assert len(result[name]) == 4
    resumed = run(ref, [variant], output, adapters, **kwargs)
    assert all(frame.resumed.all() for frame in resumed.values())
    with pytest.raises(ValueError, match="different inputs"):
        run(ref, [variant], output, adapters, channels=["IllumDNA"], **kwargs)


def test_pipeline_preflights_later_backend_and_saved_override(tmp_path, collections):
    from utils.profiling.sampling import SamplingPolicy

    ref, variant = collections

    class Invalid(pilot_fixtures.PatchProfiler):
        def describe(self):
            raise ValueError("invalid second adapter")

    output = tmp_path / "bad"
    with pytest.raises(ValueError, match="second adapter"):
        run(
            ref,
            [variant],
            output,
            {"morphem": pilot_fixtures.PatchProfiler(), "cp": Invalid()},
            no_report=True,
        )
    assert not output.exists()
    source = tmp_path / "source-plan"
    adapters = {"cp": pilot_fixtures.PatchProfiler()}
    run(
        ref,
        [],
        source,
        adapters,
        sampling_policy=SamplingPolicy(1, ("cell_line",)),
        crop_policy=CropPolicy(16),
        no_report=True,
    )
    target = tmp_path / "reused"
    run(
        ref,
        [],
        target,
        adapters,
        sampling_plan=source / "sampling_plan.parquet",
        crop_policy=CropPolicy(16),
        no_report=True,
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(source / "sampling_plan.parquet"),
        pd.read_parquet(target / "sampling_plan.parquet"),
    )
    assert pd.read_parquet(target / "sampling_plan.parquet").selected.sum() == 1


@pytest.mark.parametrize("command", ["run", "cp", "morphem"])
def test_cli_reference_only_relative_config_dry_run(
    tmp_path,
    configured_reference,
    monkeypatch,
    capsys,
    command,
):
    config, paths, ref = configured_reference
    caller = tmp_path / "caller"
    caller.mkdir()
    ids = caller / "ids.txt"
    ids.write_text(f"\n  {ref.fovs.fov_id.iloc[0]}  \n\t\n")
    monkeypatch.chdir(caller)
    before = set(tmp_path.rglob("*"))
    profile_main(
        [
            command,
            "--config",
            os.path.relpath(config, caller),
            "--variants",
            "--device",
            "cpu",
            "--families",
            "intensity",
            "--fov-ids-file",
            "ids.txt",
            "--dry-run",
        ]
    )
    output = capsys.readouterr().out
    result = json.loads(output[output.index("{\n") :])
    assert list(result["profiles"]) == (["morphem", "cp"] if command == "run" else [command])
    for name, spec in result["profiles"].items():
        assert len(spec["sources"]) == 1
        assert spec["sources"][0]["variant_id"] == "reference"
        assert spec["sources"][0]["uri"] == os.path.relpath(paths.reference, paths.profiling / name)
        assert spec["fov_ids"] == [ref.fovs.fov_id.iloc[0]]
    assert set(tmp_path.rglob("*")) == before


def test_cli_default_blurs(tmp_path, configured_reference, capsys):
    config, paths, ref = configured_reference
    for level, transform in gaussian_specs():
        degrade_collection(ref, paths.degradations / "gaussian_blur" / level, transform)
    profile_main(
        ["--config", str(config), "--profilers", "cp", "--families", "intensity", "--dry-run"]
    )
    output = capsys.readouterr().out
    result = json.loads(output[output.index("{\n") :])
    assert len(result["profiles"]["cp"]["sources"]) == 7
    assert [s["label"] for s in result["cohort"]["sources"]] == [
        f"gaussian_blur/{level}" for level, _ in gaussian_specs()
    ]


def test_cli_explicit_generic_override(tmp_path, reference, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    profile_main(
        [
            "cp",
            "--reference",
            str(reference.root),
            "--variants",
            "--output",
            "generic-profile",
            "--channels",
            "DNA",
            "--strata",
            "cell_type",
            "--max-instances-per-stratum",
            "1",
            "--crop-size",
            "16",
            "--families",
            "intensity",
            "--dry-run",
        ]
    )
    output = capsys.readouterr().out
    result = json.loads(output[output.index("{\n") :])
    assert result["cohort"]["selection"]["strata"] == ["cell_type"]
    assert result["profiles"]["cp"]["channels"] == ["DNA"]
    assert not (tmp_path / "generic-profile").exists()


def test_cli_explicit_source_and_uncapped(tmp_path, collections, capsys):
    ref, variant = collections
    output = tmp_path / "explicit"
    profile_main(
        [
            "--reference",
            str(ref.root),
            "--variants",
            str(variant.root),
            "--output-root",
            str(output),
            "--profilers",
            "cp",
            "--uncapped",
            "--families",
            "intensity",
            "--channels",
            "IllumMito",
            "--dry-run",
        ]
    )
    text = capsys.readouterr().out
    result = json.loads(text[text.index("{\n") :])
    assert result["cohort"]["selection"] == {"uncapped": True}
    assert [s["fingerprint"] for s in result["profiles"]["cp"]["sources"]] == [
        ref.fingerprint,
        variant.fingerprint,
    ]
    assert result["profiles"]["cp"]["channels"] == ["IllumMito"]
    assert not output.exists()


def test_cli_selection_errors_and_fov_validation(collections):
    for args in (
        ["--variants", "--degradations", "gaussian_blur"],
        ["--degradations", "all", "erode"],
        ["--profilers", "cp", "cp"],
    ):
        with pytest.raises(SystemExit):
            profile_main(args)
    ref, variant = collections
    fid = ref.fovs.fov_id.iloc[0]
    for ids in ([], [fid, fid], ["unknown"]):
        with pytest.raises(ValueError, match="FOV IDs"):
            select_fovs([ref, variant], ids, limit=1)


def test_report_after_all_extractions_and_report_only(tmp_path, collections, monkeypatch):
    import utils.profiling.report as report_module
    from utils.profiling import pipeline

    ref, _ = collections
    root = tmp_path / "profiles"
    calls = []

    def report(run, output=None, **kwargs):
        assert all((root / name / "_SUCCESS").is_file() for name in ("morphem", "cp"))
        calls.append((Path(run).name, output, kwargs))

    monkeypatch.setattr(report_module, "report", report)
    adapters = dict.fromkeys(("morphem", "cp"), pilot_fixtures.PatchProfiler())
    run(ref, [], root, adapters, crop_policy=CropPolicy(16))
    assert [name for name, _, _ in calls] == ["morphem", "cp"]

    def no_extraction(*args, **kwargs):
        raise AssertionError("Report must not run extraction")

    monkeypatch.setattr(pipeline, "profile_collections", no_extraction)
    calls.clear()
    profile_main(["report", "--run", str(root), "--preview-limit", "10"])
    assert [name for name, _, _ in calls] == ["morphem", "cp"]
    assert all(kwargs["preview_limit"] == 10 for _, _, kwargs in calls)


def test_real_cp_default_production_extraction(tmp_path, configured_reference):
    config, paths, ref = configured_reference
    for level, transform in gaussian_specs():
        degrade_collection(ref, paths.degradations / "gaussian_blur" / level, transform)
    args = [
        "cp",
        "--config",
        str(config),
        "--channels",
        "IllumDNA",
        "--limit",
        "1",
        "--crop-size",
        "16",
        "--families",
        "intensity",
        "--compartments",
        "nuclei",
        "--no-report",
    ]
    profile_main(args)
    manifest = pd.read_parquet(paths.cp_profiles / "manifest.parquet")
    assert len(manifest) == 7 and manifest.n_rows.eq(1).all()
    profile_main(args)
    assert pd.read_parquet(paths.cp_profiles / "manifest.parquet").resumed.all()


@pytest.mark.parametrize(
    "launcher",
    [
        "run.sh",
        "profile_blur_pilot.sh",
        "profile_blur_cp.sh",
    ],
)
def test_launchers_preserve_caller_config_and_trailing_overrides(
    tmp_path,
    configured_reference,
    launcher,
):
    config, paths, _ = configured_reference
    caller = tmp_path / "caller"
    caller.mkdir()
    repo = Path(__file__).resolve().parents[2]
    args = [
        "bash",
        str(repo / "2.degradation_profiling" / launcher),
        "--config",
        os.path.relpath(config, caller),
        "--channels",
        "IllumDNA",
        "--limit",
        "1",
        "--dry-run",
        "--variants",
        "--device",
        "cpu",
        "--families",
        "intensity",
    ]
    before = set(tmp_path.rglob("*"))
    completed = subprocess.run(
        args,
        cwd=caller,
        env={**os.environ, "PYTHON": sys.executable},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "IllumDNA" in completed.stdout
    assert set(tmp_path.rglob("*")) == before
    assert not paths.profiling.exists()
