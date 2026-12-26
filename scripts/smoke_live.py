"""Start the product with live text on a computer without a GPU, where ``serve --live`` refuses it.

Only for CI, which has no GPU: it tests the way from the microphone to the live text with the real
model. The times say nothing about the product.
"""

from __future__ import annotations

import sys

from polyglotspeech import cli


def main() -> int:
    cli.default_device = lambda: "cuda"  # only the check of the option asks for it
    return cli.main(["serve", "--route", "pl=cohere-transcribe-2", "--live", "pl"])


if __name__ == "__main__":
    sys.exit(main())
