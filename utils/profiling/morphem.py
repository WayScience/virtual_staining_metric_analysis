"""MorphEm inference, one channel per reference-nucleus-centered crop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .recipe import MORPHEM_MODEL


def preprocess(patches, *, device):
    import torch
    import torch.nn.functional as F

    # MorphEm's normalization epsilon assumes intensities on a floating-point 0–255 scale.
    x = torch.as_tensor(patches, dtype=torch.float32, device=device).unsqueeze(1)
    x = x / 65535.0 * 255.0
    x = F.instance_norm(x, eps=1e-7)
    return F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)


class MorphEmProfiler:
    def __init__(self, *, revision=None, device="cuda", cache_dir=None, local_files_only=False):
        import torch
        from huggingface_hub import hf_hub_download

        target = torch.device(device)
        if target.type == "cuda" and (
            not torch.cuda.is_available()
            or (target.index is not None and target.index >= torch.cuda.device_count())
        ):
            raise ValueError(
                f"{device} is unavailable. Choose --device cpu or an available CUDA device."
            )

        # Resolve the small config first so all batches and resumed shards use
        # the same weights and model code, even if the Hub default branch moves.
        config = hf_hub_download(
            MORPHEM_MODEL,
            "config.json",
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        self.revision = Path(config).parent.name
        self.device = str(target)
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self._model = None

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModel

            # Keep CUDA inference in FP32.
            if self.device.startswith("cuda"):
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            model, loading = AutoModel.from_pretrained(
                MORPHEM_MODEL,
                revision=self.revision,
                code_revision=self.revision,
                trust_remote_code=True,
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
                output_loading_info=True,
            )
            if loading.get("missing_keys") or loading.get("mismatched_keys"):
                raise ValueError(f"Incomplete MorphEm encoder checkpoint: {loading}")
            if any(not key.startswith("head.") for key in loading.get("unexpected_keys", [])):
                raise ValueError(f"Unexpected non-head checkpoint weights: {loading}")
            self._model = model.float().to(self.device).eval()
            if self._model.config.embed_dim != 384:
                raise ValueError("Unexpected MorphEm embedding dimension")
        return self._model

    def measure(self, images, anchors):
        """Return a dense channel block per nucleus in sampling-plan order."""
        import torch

        from .recipe import BATCH_SIZE

        model = self._load()
        for channel, image in images.items():
            batches = []
            for start in range(0, len(anchors), BATCH_SIZE):
                rows = anchors.iloc[start : start + BATCH_SIZE]
                patches = np.stack([image[r.y0 : r.y1, r.x0 : r.x1] for r in rows.itertuples()])
                with torch.inference_mode():
                    inputs = preprocess(patches, device=self.device)
                    features = model.forward_features(inputs)["x_norm_clstoken"]
                    batches.append(features.float().cpu().numpy())
            values = np.concatenate(batches)
            if values.shape != (len(anchors), 384) or not np.isfinite(values).all():
                raise ValueError(f"Invalid MorphEm embeddings for {channel}")
            yield pd.DataFrame(values, columns=[f"{channel}/cls_{i:03}" for i in range(384)])
