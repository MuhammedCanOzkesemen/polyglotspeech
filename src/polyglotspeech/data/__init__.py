"""Dataset access."""

from polyglotspeech.data.fleurs import (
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

__all__ = [
    "FLEURS_REVISION",
    "FLEURS_SAMPLE_RATE",
    "FleursFormatError",
    "FleursSample",
    "FleursSplit",
    "Split",
    "SplitStats",
    "compute_split_stats",
    "decode_audio",
    "download_split",
    "iter_samples",
    "parquet_filename",
]
