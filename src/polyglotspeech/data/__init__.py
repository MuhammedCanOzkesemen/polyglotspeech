"""Dataset access."""

from polyglotspeech.data.fleurs import (
    FLEURS_REPO_ID,
    FLEURS_REVISION,
    FLEURS_SAMPLE_RATE,
    FleursFormatError,
    FleursSample,
    FleursSplit,
    Split,
    SplitStats,
    compute_split_stats,
    decode_audio,
    download_split,
    iter_samples,
    parquet_filename,
)
from polyglotspeech.data.mls import (
    MLS_REPO_ID,
    MLS_REVISION,
    MlsSample,
    download_mls_dev,
    iter_mls_samples,
)

__all__ = [
    "FLEURS_REPO_ID",
    "FLEURS_REVISION",
    "FLEURS_SAMPLE_RATE",
    "MLS_REPO_ID",
    "MLS_REVISION",
    "FleursFormatError",
    "FleursSample",
    "FleursSplit",
    "MlsSample",
    "Split",
    "SplitStats",
    "compute_split_stats",
    "decode_audio",
    "download_mls_dev",
    "download_split",
    "iter_mls_samples",
    "iter_samples",
    "parquet_filename",
]
