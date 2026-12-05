import json
import os

import numpy as np
import pandas as pd
import pytest
import tifffile

from utils.degradation.degrade import degrade_collection
from utils.degradation.transforms import gaussian_spec
from utils.fov_ingestion.collection import MicroscopyCollection
from utils.fov_ingestion.ingest import ingest
from utils.profiling import CropPolicy, FeatureBatch, MorphEmProfiler, profile_collections
from utils.profiling.compare import iter_comparisons, write_comparisons


@pytest.fixture
def collections(tmp_path):
    outlines = tmp_path / "outlines" / "P"
    outlines.mkdir(parents=True)
    illumination = {}
    for channel in ("DNA", "Mito"):
        path = tmp_path / f"{channel}_illumination.npy"
        np.save(path, np.full((64, 64), 0.1, dtype=np.float32))
        illumination["P", channel] = (path, "subtract")
    rows = []
    for site in ("1", "2"):
        row = {
            "Metadata_Plate": "P",
            "Metadata_Well": "A01",
            "Metadata_Site": site,
            "cell_line": "pilot",
            "seeding_density": "100",
        }
        for channel in ("DNA", "Mito"):
            a = np.random.default_rng(int(site) + len(channel)).integers(
                0, 60000, (64, 64), dtype=np.uint16
            )
            path = tmp_path / f"{site}_{channel}.tiff"
            tifffile.imwrite(path, a)
            row["FileName_" + channel] = str(path)
        rows.append(row)
        for kind in ("Cells", "Nuclei"):
            a = np.zeros((64, 64, 3), np.uint8)
            for lo, hi in ((2, 6), (24, 34)):
                if kind == "Cells" and lo == 24:
                    lo, hi = 20, 40
                a[lo:hi, lo, 1] = a[lo:hi, hi - 1, 1] = 255
                a[lo, lo:hi, 1] = a[hi - 1, lo:hi, 1] = 255
            tifffile.imwrite(outlines / f"{kind}Outlines_P_A01_{site}.tiff", a, photometric="rgb")
    ref = tmp_path / "reference"
    ingest(
        pd.DataFrame(rows),
        outlines.parent,
        ref,
        dataset_id="pilot",
        illumination=illumination,
        output_channels={"DNA": "IllumDNA", "Mito": "IllumMito"},
    )
    ref = MicroscopyCollection(ref)
    variant = tmp_path / "blur"
    degrade_collection(ref, variant, gaussian_spec(2), channels=["IllumDNA", "IllumMito"])
    return ref, MicroscopyCollection(variant)


class StatisticsProfiler:
    """Full-FOV plugin fixture, demonstrating the future CP adapter contract."""

    def describe(self):
        return {
            "name": "statistics-test",
            "version": "1",
            "input_scope": "full_fov",
            "requires_masks": True,
            "allow_nan": False,
            "feature_names": ["mean", "std"],
        }

    def profile_fov(self, context, batch_size):
        observations, values = [], []
        for channel, image in context.images.items():
            for obj in context.objects.itertuples(index=False):
                mask = context.masks[obj.compartment] == obj.label
                observations.append(
                    {
                        "object_id": obj.object_id,
                        "compartment": obj.compartment,
                        "crop_id": None,
                        "channels": [channel],
                    }
                )
                values.append([image[mask].mean(), image[mask].std()])
        yield FeatureBatch(pd.DataFrame(observations), np.asarray(values))


class PatchProfiler:
    def describe(self):
        return {
            "name": "patch-test",
            "version": "1",
            "input_scope": "patch",
            "requires_masks": False,
            "feature_names": ["mean", "std"],
        }

    def profile_fov(self, context, batch_size):
        for channel, image in context.images.items():
            for r in context.anchors.loc[context.anchors.eligible.eq(True)].itertuples(index=False):
                patch = image[r.y0 : r.y1, r.x0 : r.x1]
                yield FeatureBatch(
                    pd.DataFrame(
                        [
                            {
                                "object_id": r.object_id,
                                "compartment": "nuclei",
                                "crop_id": r.crop_id,
                                "channels": [channel],
                            }
                        ]
                    ),
                    np.array([[patch.mean(), patch.std()]]),
                )


def test_patch_matching_resume_and_comparison(tmp_path, collections):
    ref, variant = collections
    from scipy.ndimage import gaussian_filter

    for source in (ref, variant):
        registry = source.images.loc[source.images.role.eq("intensity")]
        assert set(registry.channel) == {"IllumDNA", "IllumMito"}
        assert registry.dtype.eq("float32").all()
        assert registry.intensity_scale.eq("raw").all()
        assert registry.normalization_divisor.eq(65535).all()
        assert registry.illumination_method.eq("subtract").all()
    metadata = ref.metadata().set_index("fov_id")
    for fid in ref.fovs.fov_id:
        original = ref.read_fov(fid)
        blurred = variant.read_fov(fid)
        normalized = variant.read_fov(fid, normalize=True)
        for channel in ("DNA", "Mito"):
            key = ("intensity", "Illum" + channel)
            raw = tifffile.imread(metadata.loc[fid, "FileName_" + channel])
            corrected = np.clip(
                raw.astype(np.float32) - np.float32(65535) * np.float32(0.1), 0, 65535
            )
            np.testing.assert_array_equal(original[key], corrected)
            np.testing.assert_allclose(blurred[key], gaussian_filter(corrected, 2))
            np.testing.assert_allclose(normalized[key], blurred[key] / np.float32(65535))
            image = variant.images.loc[
                variant.images.fov_id.eq(fid) & variant.images.channel.eq(key[1])
            ].iloc[0]
            expected_id = ref.images.loc[
                ref.images.fov_id.eq(fid) & ref.images.channel.eq(key[1]), "image_id"
            ].item()
            assert image.reference_image_id == expected_id
        for kind in ("cells", "nuclei"):
            np.testing.assert_array_equal(original["labels", kind], blurred["labels", kind])
        for expected, actual in zip(ref.object_tables(fid), variant.object_tables(fid)):
            pd.testing.assert_frame_equal(expected, actual)
    out = tmp_path / "profile"
    results = profile_collections(ref, [variant], out, PatchProfiler(), crop_policy=CropPolicy(16))
    assert len(results) == 4 and set(results.n_rows) == {2}
    anchors = pd.read_parquet(out / "anchors.parquet")
    assert len(anchors) == 4 and anchors.eligible.sum() == 2
    assert anchors.loc[~anchors.eligible, "exclusion_reason"].eq("crop_crosses_fov_boundary").all()
    for fid in ref.fovs.fov_id:
        masks = ref.read_fov(fid, channels=[])["labels", "nuclei"]
        for r in anchors.loc[anchors.fov_id.eq(fid)].itertuples(index=False):
            assert masks[r.center_y, r.center_x] == r.label
    pairs = pd.concat(iter_comparisons(out), ignore_index=True)
    assert len(pairs) == 4 and pairs.cosine_valid.all()
    assert np.isfinite(pairs.cosine_distance).all()
    assert write_comparisons(out, tmp_path / "comparison.parquet") == 4
    resumed = profile_collections(ref, [variant], out, PatchProfiler(), crop_policy=CropPolicy(16))
    assert resumed.resumed.all()
    with pytest.raises(ValueError, match="different inputs"):
        profile_collections(ref, [variant], out, PatchProfiler(), crop_policy=CropPolicy(18))


def test_full_fov_adapter_includes_cells_and_edge_objects(tmp_path, collections):
    ref, variant = collections
    out = tmp_path / "full_fov"
    result = profile_collections(
        ref, [variant], out, StatisticsProfiler(), crop_policy=CropPolicy(16)
    )
    assert set(result.n_rows) == {8}  # 2 nuclei + 2 cells, 2 channels, including edge objects
    first = pd.read_parquet(out / result.iloc[0].feature_uri)
    assert set(first.compartment) == {"cells", "nuclei"}
    assert first.crop_id.isna().all()


def test_empty_eligible_cohort(tmp_path, collections):
    ref, variant = collections
    out = tmp_path / "empty"
    result = profile_collections(ref, [variant], out, PatchProfiler())
    spec = json.loads((out / "run.json").read_text())
    assert spec["crop_policy"] == CropPolicy().descriptor()
    assert result.n_rows.sum() == 0
    assert write_comparisons(out, tmp_path / "empty-comparison.parquet") == 0
    resumed = profile_collections(ref, [variant], out, PatchProfiler(), crop_policy=CropPolicy(128))
    assert resumed.resumed.all()
    with pytest.raises(TypeError, match="CropPolicy or None"):
        profile_collections(ref, [], tmp_path / "bad-policy", PatchProfiler(), crop_policy=16)


def test_failed_adapter_cleanup_and_resume(tmp_path, collections):
    ref, variant = collections

    class FailOnce(PatchProfiler):
        fail = True
        calls = 0

        def profile_fov(self, context, batch_size):
            self.calls += 1
            if self.calls == 2 and self.fail:
                raise RuntimeError("simulated profiler failure")
            yield from super().profile_fov(context, batch_size)

    p = FailOnce()
    out = tmp_path / "retry"
    with pytest.raises(RuntimeError, match="simulated"):
        profile_collections(ref, [variant], out, p, crop_policy=CropPolicy(16))
    assert not (out / "_SUCCESS").exists() and not (out / ".profile.lock").exists()
    assert not list((out / "shards").glob(".*"))
    p.fail = False
    result = profile_collections(ref, [variant], out, p, crop_policy=CropPolicy(16))
    assert result.resumed.sum() == 1


def test_invalid_identity_rejected(tmp_path, collections):
    ref, variant = collections

    class Wrong(PatchProfiler):
        def profile_fov(self, context, batch_size):
            for batch in super().profile_fov(context, batch_size):
                batch.observations["object_id"] = "not-an-object"
                yield batch

    with pytest.raises(ValueError, match="unknown reference object"):
        profile_collections(ref, [variant], tmp_path / "bad", Wrong(), crop_policy=CropPolicy(16))


def test_preprocess_batch_independence():
    torch = pytest.importorskip("torch")
    from utils.profiling.morphem import preprocess

    torch.set_num_threads(2)
    patches = np.random.default_rng(0).uniform(0, 65535, (3, 16, 16)).astype(np.float32)
    a = preprocess(patches, device="cpu")
    b = torch.cat([preprocess(p[None], device="cpu") for p in patches])
    torch.testing.assert_close(a, b)
    assert a.shape == (3, 1, 224, 224)
    constant = preprocess(np.ones((1, 16, 16), np.float32) * 1000, device="cpu")
    assert torch.isfinite(constant).all()


def test_real_morphem_end_to_end(tmp_path, collections):
    cache = os.environ.get("MORPHEM_TEST_CACHE")
    if not cache:
        pytest.skip("Set MORPHEM_TEST_CACHE to a cache containing the pinned checkpoint")
    import torch

    torch.set_num_threads(2)
    ref, variant = collections
    profiler = MorphEmProfiler(device="cpu", cache_dir=cache, local_files_only=True)
    out = tmp_path / "morphem"
    result = profile_collections(
        ref, [variant], out, profiler, crop_policy=CropPolicy(16), batch_size=2
    )
    assert result.n_rows.sum() == 8
    frame = pd.read_parquet(out / result.iloc[0].feature_uri)
    assert np.stack(frame.features).shape == (2, 384)
    assert np.isfinite(np.stack(frame.features)).all()
    pairs = pd.concat(iter_comparisons(out))
    assert len(pairs) == 4 and pairs.cosine_valid.all()


def test_cli_real_model(tmp_path, collections):
    cache = os.environ.get("MORPHEM_TEST_CACHE")
    if not cache:
        pytest.skip("Requires cached checkpoint")
    import subprocess
    import sys

    ref, variant = collections
    out = tmp_path / "cli"
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    subprocess.run(
        [
            sys.executable,
            "-m",
            "utils.profiling",
            "morphem",
            "--reference",
            str(ref.root),
            "--variants",
            str(variant.root),
            "--output",
            str(out),
            "--crop-size",
            "16",
            "--channels",
            "IllumDNA",
            "--limit",
            "1",
            "--device",
            "cpu",
            "--cache-dir",
            cache,
            "--local-files-only",
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "utils.profiling",
            "compare",
            "--run",
            str(out / "morphem"),
            "--output",
            str(tmp_path / "cli-comparison.parquet"),
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert len(pd.read_parquet(tmp_path / "cli-comparison.parquet")) == 1
