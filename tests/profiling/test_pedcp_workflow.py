"""Config-driven downstream work uses completed catalogs, not source mounts."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import tifffile
from degradation import test_backend as backend_fixtures

from utils.degradation.degrade import degrade_collection
from utils.degradation.transforms import degradation_specs, gaussian_specs
from utils.fov_ingestion.collection import MicroscopyCollection
from utils.fov_ingestion.ingest import ingest
from utils.fov_ingestion.writer import digest
from utils.pedcp_workflow import WorkflowPaths, discover_degradation_variants
from utils.profiling import cli, cp_measure, recipe, report, sampling
from utils.profiling.cli import main as profile_main
from utils.project_config import load_project_config

inputs = backend_fixtures.inputs
reference = backend_fixtures.reference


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
def configured_reference(workflow, inputs):
    config, paths = workflow
    frame, outlines = inputs
    # The shared fixture has 32x32 DNA images and one central nucleus per FOV.
    # Pad its real images/outlines to fit the production 128x128 crop policy.
    for name in frame.FileName_DNA:
        image = tifffile.imread(name)
        tifffile.imwrite(name, np.pad(image, 64, mode="reflect"))
    for path in outlines.glob("P/*.tiff"):
        image = tifffile.imread(path)
        tifffile.imwrite(path, np.pad(image, ((64, 64), (64, 64), (0, 0))), photometric="rgb")
    ingest(
        frame.assign(cell_line="test"),
        outlines,
        paths.reference,
        dataset_id="test",
        pixel_size_um=0.593,
        output_channels={"DNA": "IllumDNA"},
    )
    return config, paths, MicroscopyCollection(paths.reference)


@pytest.fixture
def production_blurs(configured_reference):
    config, paths, ref = configured_reference
    for level, transform in gaussian_specs():
        degrade_collection(ref, paths.degradations / "gaussian_blur" / level, transform)
    return config, paths, ref


def test_workflow_paths_relative_roots_without_source_directories(tmp_path, workflow):
    _, paths = workflow
    root = tmp_path / "artifacts" / "pedcp90"
    assert paths.config.metadata_root == tmp_path / "missing-metadata"
    assert paths.config.image_root == tmp_path / "unmounted-images"
    assert paths.config.outline_root == tmp_path / "unmounted-outlines"
    expected = {
        "reference": root / "reference",
        "degradations": root / "degradation" / "full",
        "profiling": root / "profiling" / "production",
        "morphem_profiles": root / "profiling" / "production" / "morphem",
        "cp_profiles": root / "profiling" / "production" / "cp",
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


def test_default_inputs_are_reference_and_six_blurs(production_blurs):
    config, paths, ref = production_blurs
    args = SimpleNamespace(
        config=config,
        reference=None,
        degradation_root=None,
        output=None,
        variants=None,
        degradations=None,
        workers=None,
    )
    sources, labels = cli.inputs(args)
    assert len(sources) == 7
    assert sources[0].fingerprint == ref.fingerprint
    assert [source.root for source in sources[1:]] == [
        paths.degradations / "gaussian_blur" / level for level, _ in gaussian_specs()
    ]
    assert labels == ["Reference", *[f"gaussian_blur/{level}" for level, _ in gaussian_specs()]]
    assert args.output == paths.profiling
    assert args.workers == paths.config.workers == 19
    assert not paths.profiling.exists()


@pytest.mark.parametrize("explicit_config", [False, True])
@pytest.mark.parametrize("workers", [None, 3])
def test_worker_config_default_and_override(
    configured_reference, monkeypatch, explicit_config, workers
):
    from utils import project_config

    config, paths, ref = configured_reference
    loaded = []

    def load(path):
        loaded.append(path)
        return load_project_config(path or config)

    monkeypatch.setattr(project_config, "load_project_config", load)
    args = SimpleNamespace(
        config=config if explicit_config else None,
        reference=ref.root,
        degradation_root=None,
        output=None,
        variants=[],
        degradations=None,
        workers=workers,
    )
    cli.inputs(args)
    assert args.workers == (19 if workers is None else workers)
    assert loaded == ([args.config] if explicit_config or workers is None else [])
    assert args.output == paths.profiling
    assert not args.output.exists()


def test_dense_cp_extraction_resume_and_config_change(tmp_path, production_blurs, monkeypatch):
    config, paths, ref = production_blurs
    # Exercise real CP measurements while keeping this orchestration test focused.
    monkeypatch.setattr(recipe, "CP_FAMILIES", ("intensity",))
    args = [
        "run",
        "--config",
        str(config),
        "--profilers",
        "cp",
        "--workers",
        "1",
        "--channels",
        "IllumDNA",
        "--no-report",
    ]
    profile_main(args)
    plan_path = paths.profiling / "sampling_plan.parquet"
    plan = pd.read_parquet(plan_path)
    assert len(plan) == 2 and plan.fov_id.nunique() == 2
    assert set(plan.fov_id) == set(ref.fovs.fov_id)
    assert (plan.y1 - plan.y0).eq(128).all()
    cohort = json.loads((paths.profiling / "cohort.json").read_text())
    spec = json.loads((paths.cp_profiles / "run.json").read_text())
    assert spec["format"] == cohort["format"] == "dense-v1"
    assert spec["cohort"] == cohort
    assert cohort["plan_digest"] == digest(plan.to_json())
    assert len(cohort["sources"]) == 7
    assert cohort["channels"] == ["IllumDNA"]
    assert (paths.cp_profiles / "_SUCCESS").read_text() == digest(spec)
    names = json.loads((paths.cp_profiles / "features.json").read_text())
    assert {name.split("/")[0] for name in names} == {"nuclei", "cells"}
    shards = sorted((paths.cp_profiles / "shards").glob("*.parquet"))
    assert len(shards) == 14
    for i, source in enumerate(cohort["sources"]):
        for fid, anchors in plan.groupby("fov_id"):
            frame = pd.read_parquet(paths.cp_profiles / "shards" / f"{fid}.{i}.parquet")
            assert frame.object_id.tolist() == anchors.object_id.tolist()
            assert frame.attrs == {"schema_id": digest(names), "fov_id": fid, "source": source}
            values = np.stack(frame.features)
            assert values.shape == (len(anchors), len(names))
            assert values.dtype == np.float32 and np.isfinite(values).all()
    backend, rows, matrix, n_ref = report.load_profiles(paths.cp_profiles, tmp_path / "dense.dat")
    assert backend == "cp" and n_ref == 2 and matrix.shape == (14, len(names))
    assert rows.groupby("object_id").source_id.nunique().eq(7).all()
    assert not (paths.cp_profiles / "report").exists()
    saved = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in [plan_path, *shards]}

    def no_recompute(*args, **kwargs):
        raise AssertionError("Resume must reuse the saved plan and feature shards")

    monkeypatch.setattr(sampling, "candidates", no_recompute)
    monkeypatch.setattr(cp_measure, "measure", no_recompute)
    profile_main(args)
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in saved} == saved
    with pytest.raises(ValueError, match="configuration changed.*new output root"):
        profile_main([*args, "--seed", str(recipe.SEED + 1)])


@pytest.mark.parametrize("sources", [[], ["--variants"]], ids=["six-blurs", "reference-only"])
def test_cli_dry_run_creates_no_output(tmp_path, production_blurs, capsys, sources):
    config, paths, _ = production_blurs
    before = set(tmp_path.rglob("*"))
    profile_main(["run", "--config", str(config), "--channels", "IllumDNA", "--dry-run", *sources])
    text = capsys.readouterr().out
    assert f"2 selected nuclei | {1 if sources else 7} sources" in text
    assert set(tmp_path.rglob("*")) == before
    assert not paths.profiling.exists()


@pytest.mark.parametrize(
    "args",
    [
        ["--variants", "--degradations", "gaussian_blur"],
        ["--profilers", "cp", "cp"],
        ["--workers", "0"],
        ["--workers", "-1"],
        ["--threads-per-worker", "0"],
    ],
)
def test_cli_rejects_invalid_selection(args):
    with pytest.raises(SystemExit):
        profile_main(["run", *args])


def test_launcher_preserves_relative_config_from_other_cwd(tmp_path, configured_reference):
    config, paths, _ = configured_reference
    caller = tmp_path / "caller"
    caller.mkdir()
    repo = Path(__file__).resolve().parents[2]
    args = [
        "bash",
        str(repo / "2.degradation_profiling" / "run.sh"),
        "--config",
        os.path.relpath(config, caller),
        "--channels",
        "IllumDNA",
        "--dry-run",
        "--variants",
        "--device",
        "cpu",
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
    assert "2 selected nuclei | 1 sources" in completed.stdout
    assert set(tmp_path.rglob("*")) == before
    assert not paths.profiling.exists()
