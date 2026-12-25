"""Are the files of the sound classifier the weights that their author published as Apache 2.0?

We load CED from a repository that names no licence. Its author publishes the same model with one.
This compares every tensor of the two, first in 32 bits and then the 8-bit file that we use.

    uv run --with onnx==1.24.0 python scripts/weights_source.py
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import onnx
from huggingface_hub import hf_hub_download
from onnx import numpy_helper
from safetensors.numpy import load_file

from polyglotspeech.pipeline.soundcheck import CED

AUTHOR = ("mispeech/ced-base", "db3e14a8db4c21b56b165261c39649741a900e7f")  # Apache 2.0
SMALLEST = 1000  # smaller tensors could be equal by chance


def tensors(name: str) -> dict[str, Any]:
    path = hf_hub_download(CED.repo_id, name, revision=CED.revision)
    return {t.name: numpy_helper.to_array(t) for t in onnx.load(path).graph.initializer}


def main() -> int:
    path = hf_hub_download(AUTHOR[0], "model.safetensors", revision=AUTHOR[1])
    published = {
        name: values for name, values in load_file(path).items() if values.size >= SMALLEST
    }
    ours = tensors("model.onnx")
    found: dict[str, str] = {}
    for name, values in published.items():
        for other, candidate in ours.items():
            if candidate.size != values.size:
                continue
            # A converted linear layer is stored transposed.
            forms = [candidate, candidate.T] if candidate.ndim == 2 else [candidate]
            if any(f.shape == values.shape and np.array_equal(f, values) for f in forms):
                found[name] = other
                break
    size = sum(published[name].size for name in found)
    total = sum(values.size for values in published.values())
    print(f"32 bits: {len(found)} of {len(published)} tensors equal, {size / total:.4%} of values")
    for name in sorted(set(published) - set(found)):
        values = published[name]
        print("  without an equal:", name, values.shape)
        # The table of positions grows with the longest sound that the converted file accepts.
        for other, candidate in ours.items():
            if candidate.ndim == values.ndim and candidate.shape[:-1] == values.shape[:-1]:
                shared = min(candidate.shape[-1], values.shape[-1])
                far = np.abs(candidate[..., :shared] - values[..., :shared]).max()
                print("    like", other, candidate.shape, f"largest difference {far:.6f}")

    small = tensors("model.int8.onnx")
    equal = rounded = 0
    for name in sorted(set(ours) & {n.removesuffix("_quantized") for n in small}):
        values = ours[name]
        if values.size < SMALLEST:
            continue
        if name in small:
            equal += np.array_equal(small[name], values)
            continue
        scale, zero = small[f"{name}_scale"], small[f"{name}_zero_point"].astype(np.int32)
        restored = (small[f"{name}_quantized"].astype(np.int32) - zero) * scale
        if restored.shape != values.shape:
            restored = restored.T
        rounded += bool(np.abs(restored - values).max() <= 0.51 * np.max(scale))
    print(f"8 bits: {equal} tensors equal, {rounded} equal after rounding")
    return 0 if found and size / total > 0.99 else 1


if __name__ == "__main__":
    sys.exit(main())
