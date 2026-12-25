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
from polyglotspeech.data.mediaspeech import (
    MEDIASPEECH_REPO_ID,
    MEDIASPEECH_REVISION,
    MediaSpeechSample,
    download_mediaspeech,
    iter_mediaspeech_samples,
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
    "MEDIASPEECH_REPO_ID",
    "MEDIASPEECH_REVISION",
    "MLS_REPO_ID",
    "MLS_REVISION",
    "FleursFormatError",
    "FleursSample",
    "FleursSplit",
    "MediaSpeechSample",
    "MlsSample",
    "Split",
    "SplitStats",
    "compute_split_stats",
    "decode_audio",
    "download_mediaspeech",
    "download_mls_dev",
    "download_split",
    "iter_mediaspeech_samples",
    "iter_mls_samples",
    "iter_samples",
    "parquet_filename",
]
