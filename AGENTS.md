# AI-assisted development rules

This project is developed with AI coding assistants (Claude Code for implementation,
ChatGPT for independent review). These rules keep the codebase maintainable no matter who,
or what, wrote a line.

## Every change
1. Passes `ruff check`, `ruff format --check`, `mypy --strict` and `pytest` (≥ 80% coverage).
   CI enforces this; there are no exceptions and no `# type: ignore` without a comment
   explaining why.
2. Is read and understood by the human maintainer before it is committed. Code the
   maintainer cannot explain is not merged.
3. Comes with tests. Bug fixes come with a test that fails without the fix.
4. Keeps unit tests offline. Network and GPU work belongs in explicit scripts, not tests.

## Results and claims
- No number goes into the README unless it was produced by a committed script or notebook,
  and the raw result file is kept.
- The `test` split is used only for final evaluation. Model selection uses `validation`.
- Negative results are reported, not hidden.

## Security
- Never log audio or transcripts.
- Never load models or datasets with `trust_remote_code=True`.
- Never commit secrets, data, audio or model weights (see `.gitignore`).
- Pin dataset and model revisions to full commit hashes.

## Dependencies
- Add a dependency only when the day's work needs it, with `uv add`, and commit `uv.lock`.
- Prefer well-maintained libraries over new code; prefer new code over a heavy library used
  for one function.

## Style
- Small modules with one responsibility. Public functions have docstrings and type hints.
- Code, comments, documentation and commit messages are written in English.
