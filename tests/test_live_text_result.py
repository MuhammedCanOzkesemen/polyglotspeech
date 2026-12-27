"""The numbers in docs/live-text.md follow from the stored run of the product on a GPU."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULT = json.loads((ROOT / "results/live-text-product-883d1b7/result.json").read_text("utf-8"))
DOCUMENT = (ROOT / "docs/live-text.md").read_text("utf-8")


def _typical(values: list[float]) -> list[float]:
    return [round(float(x), 2) for x in np.percentile(values, [50, 95])]


def test_the_summary_follows_from_the_recordings() -> None:
    rows = RESULT["rows"]
    extra = [row["waited"] - row["waited_without"] for row in rows]
    assert len(rows) == 40
    assert all(row["same_text"] and row["failed"] == 0 for row in rows)
    assert _typical([row["first_text"] for row in rows]) == RESULT["first_text"]
    assert _typical([row["waited"] for row in rows]) == RESULT["final_text"]
    assert _typical([row["waited_without"] for row in rows]) == RESULT["final_text_without"]
    assert _typical(extra) == RESULT["extra_wait"]
    assert all(RESULT["limits"].values())


def test_the_document_tells_the_slow_end_as_well() -> None:
    rows = RESULT["rows"]
    extra = [row["waited"] - row["waited_without"] for row in rows]
    first, final, without = (
        RESULT[key] for key in ("first_text", "final_text", "final_text_without")
    )
    assert f"{first[0]} / {first[1]} s" in DOCUMENT
    assert f"{final[1]} s instead of {without[1]} s" in DOCUMENT
    assert f"0 of {sum(len(row['attempts']) for row in rows)}" in DOCUMENT
    long, longer = (sum(x > limit for x in extra) for limit in (0.5, 1.0))
    assert f"In {long} of 40 recordings the extra wait was longer than 0.5 s" in DOCUMENT
    assert f"in {longer} longer than 1 s" in DOCUMENT
    assert f"at most {max(extra):.2f} s" in DOCUMENT
