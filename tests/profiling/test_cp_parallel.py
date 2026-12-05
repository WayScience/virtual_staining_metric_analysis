import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from utils.profiling import CPMeasureProfiler, CropPolicy, SamplingPolicy, profile_collections

from . import test_cp_profiling_regression as fixture_module
from .test_cp_profiling_regression import PatchProfiler

collections = fixture_module.collections


def test_spawn_workers_match_serial_all_families_and_log_warnings(tmp_path, collections, capsys):
    reference, variant = collections
    profiler = CPMeasureProfiler()
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    a = profile_collections(reference, [variant], serial, profiler, crop_policy=CropPolicy(16))
    before = os.environ.get("OPENBLAS_NUM_THREADS")
    b = profile_collections(
        reference, [variant], parallel, profiler, crop_policy=CropPolicy(16), workers=2
    )
    assert os.environ.get("OPENBLAS_NUM_THREADS") == before
    assert set(b.worker_pid) - {os.getpid()} == set(b.worker_pid)
    assert len(b) == 4 and not b.resumed.any()
    pd.testing.assert_frame_equal(
        pd.read_parquet(serial / "anchors.parquet"), pd.read_parquet(parallel / "anchors.parquet")
    )
    for left, right in zip(a.itertuples(), b.itertuples()):
        x = pd.read_parquet(serial / left.feature_uri)
        y = pd.read_parquet(parallel / right.feature_uri)
        pd.testing.assert_frame_equal(x.drop(columns="features"), y.drop(columns="features"))
        np.testing.assert_allclose(
            np.stack(x.features), np.stack(y.features), rtol=1e-6, atol=1e-7, equal_nan=True
        )
    logs = list((parallel / "warnings").glob("*.jsonl"))
    assert logs
    for path in logs:
        records = [json.loads(line) for line in path.read_text().splitlines()]
        assert len({(r["source_id"], r["fov_id"]) for r in records}) == 1
        assert all(r["category"] == "RuntimeWarning" and r["count"] > 0 for r in records)
    assert "RuntimeWarning:" not in capsys.readouterr().err
    invocation = json.loads((parallel / "invocation.json").read_text())
    assert invocation["workers"] == 2 and invocation["threads_per_worker"] == 1


def test_parallel_sampling_and_repeated_run(tmp_path, collections):
    reference, variant = collections
    out = tmp_path / "sampled"
    profiler = CPMeasureProfiler(families=["intensity"])
    args = {"crop_policy": CropPolicy(16), "sampling_policy": SamplingPolicy(1), "workers": 2}
    result = profile_collections(reference, [variant], out, profiler, **args)
    assert result.n_rows.sum() == 8  # nucleus + cell, two channels, two sources
    assert pd.read_parquet(out / "sampling_plan.parquet").selected.sum() == 1
    assert profile_collections(reference, [variant], out, profiler, **args).resumed.all()


def test_worker_failure_releases_lock_after_workers_exit(tmp_path, collections):
    reference, variant = collections
    out = tmp_path / "failure"
    path = reference.root / "fovs" / reference.fovs.iloc[0].fov_id / "objects.parquet"
    missing = path.with_suffix(".hidden")
    path.rename(missing)
    profiler = CPMeasureProfiler(families=["intensity"])
    try:
        with pytest.raises(FileNotFoundError):
            profile_collections(
                reference, [variant], out, profiler, crop_policy=CropPolicy(16), workers=2
            )
        assert not (out / "_SUCCESS").exists()
        assert not (out / ".profile.lock").exists()
    finally:
        missing.rename(path)
    assert (
        len(
            profile_collections(
                reference, [variant], out, profiler, crop_policy=CropPolicy(16), workers=2
            )
        )
        == 4
    )


def test_cli_parallel(tmp_path, collections):
    reference, variant = collections
    out = tmp_path / "cli_parallel"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "utils.profiling",
            "cp",
            "--reference",
            str(reference.root),
            "--variants",
            str(variant.root),
            "--output",
            str(out),
            "--crop-size",
            "16",
            "--workers",
            "2",
            "--threads-per-worker",
            "1",
            "--families",
            "intensity",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "cp" / "_SUCCESS").exists()
    assert "CP workers=2" in result.stdout


def test_reject_invalid_workers_and_non_cp_parallel(tmp_path, collections):
    reference, _ = collections
    for workers in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="positive integers"):
            profile_collections(reference, [], tmp_path / "bad", PatchProfiler(), workers=workers)
    with pytest.raises(ValueError, match="only CPMeasureProfiler"):
        profile_collections(reference, [], tmp_path / "bad", PatchProfiler(), workers=2)
