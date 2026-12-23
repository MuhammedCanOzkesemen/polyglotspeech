"""The success criteria for a fine-tuned Polish model, fixed before the runs they judge.

See docs/evaluation-results.md, section 3. They decide whether a model is worth confirming on
unseen data; meeting them on development data is not a final result.
"""

from __future__ import annotations

from typing import Any

from polyglotspeech.eval.compare import BETTER, WORSE
from polyglotspeech.eval.errors import REPETITION


def success_checks(primary: dict[str, Any], guard: dict[str, Any]) -> dict[str, bool]:
    """Apply the criteria to two reports written by ``polyglotspeech compare``.

    Args:
        primary: Candidate against the base model on FLEURS validation.
        guard: The same candidate against the same base model on MLS dev.
    """
    if primary["candidate"]["adapter"] != guard["candidate"]["adapter"]:
        raise ValueError("The two reports are about different candidates")
    loops = [r["errors"]["candidate"]["decoding_failures"][REPETITION] for r in (primary, guard)]
    return {
        "FLEURS better": primary["wer"]["conclusion"] == BETTER,
        "MLS not worse": guard["wer"]["conclusion"] != WORSE,
        "no decoding loops": not any(loops),
    }
