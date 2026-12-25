"""A transcript together with how sure the model was of it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Hypothesis:
    """Text for one piece of audio. The text is left out of ``repr``, so it cannot reach a log.

    ``confidence`` is the geometric mean of the probabilities of the chosen tokens, between 0 and
    1, or None if the engine does not report it. It is not a probability of being right, and
    values of different models or engines must not be compared.
    """

    text: str = field(repr=False)
    confidence: float | None = None


def join_hypotheses(hypotheses: Sequence[Hypothesis]) -> Hypothesis:
    """One text for all pieces of a recording, as uncertain as its least certain piece."""
    confidences = [h.confidence for h in hypotheses if h.confidence is not None]
    return Hypothesis(
        " ".join(h.text for h in hypotheses if h.text), min(confidences, default=None)
    )


class ConfidenceRecorder:
    """Reads the scores of greedy decoding with transformers and never changes them.

    Passed to ``generate`` as the last logits processor. It keeps two numbers per audio instead of
    the scores of the whole vocabulary for every token.
    """

    def __init__(self, end_tokens: int | Sequence[int]) -> None:
        self._end_tokens = [end_tokens] if isinstance(end_tokens, int) else list(end_tokens)
        self._log_probability: Any = None
        self._tokens: Any = None
        self._running: Any = None

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        import torch  # optional dependency, imported on use

        best = scores.float().log_softmax(dim=-1).max(dim=-1)  # greedy decoding takes this token
        if self._running is None:
            self._running = torch.ones_like(best.indices, dtype=torch.bool)
            self._tokens = torch.zeros_like(best.indices)
            self._log_probability = torch.zeros_like(best.values)
        self._log_probability += torch.where(self._running, best.values, 0.0)
        self._tokens += self._running
        ends = torch.tensor(self._end_tokens, device=best.indices.device)
        self._running = self._running & ~torch.isin(best.indices, ends)
        return scores

    def confidences(self) -> list[float]:
        """The confidence of every row, once decoding has finished."""
        values: list[float] = (self._log_probability / self._tokens).exp().tolist()
        return values
