"""Edit the study design here. The CLI handles paths and compute resources."""

SEED = 42
CHANNELS = ("IllumAGP", "IllumDNA", "IllumER", "IllumMito", "IllumRNA")
DEGRADATIONS = ("gaussian_blur",)

# Sample eligible reference nuclei once. Both backends reuse their identities.
STRATA = ("cell_line", "seeding_density", "Metadata_Plate", "Metadata_Well", "Metadata_Site")
MAX_PER_STRATUM = 50
CROP_SIZE = 128
BATCH_SIZE = 128

COMPARTMENTS = ("nuclei", "cells")
CP_FAMILIES = (
    "sizeshape",
    "zernike",
    "feret",
    "intensity",
    "texture",
    "granularity",
    "radial_distribution",
    "radial_zernikes",
    "costes",
    "pearson",
    "manders_fold",
    "rwc",
    "overlap",
)
TEXTURE_SCALES = (3,)
GRAY_LEVELS = 256
CHANNEL_PAIRS = True

MORPHEM_MODEL = "CaicedoLab/MorphEm"
MAX_FEATURE_MISSING = 0.20
PCA_VARIANCE = 0.95
UMAP_NEIGHBORS = 30
UMAP_MIN_DIST = 0.15
