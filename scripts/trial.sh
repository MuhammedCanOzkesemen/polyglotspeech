#!/usr/bin/env bash
# Install and start the product on a Linux machine, for example in a GitHub codespace:
#
#   bash scripts/trial.sh pl        one or more of: pl en tr
#   bash scripts/trial.sh --sound-check en pl    as well, with the new sound check in English
#
# Polish and English share one model (4 GB to download). Turkish has its own (3 GB). Start one of the
# two at a time on a machine with 16 GB. The page listens only on this machine. In a codespace, open
# port 8000 from the "Ports" tab, and keep its visibility "Private": the product has no login.
set -euo pipefail
cd "$(dirname "$0")/.."

UV_VERSION=0.14.0
[ "$(uname -s)" = Linux ] || { echo "This script is for Linux, not for this computer."; exit 1; }
[ $# -gt 0 ] || { echo "Usage: bash scripts/trial.sh LANGUAGE ...   (pl, en, tr)"; exit 2; }
options=()
if [ "$1" = --sound-check ]; then # new, in English only: rejects coughs and keys (docs/sound-check.md)
  options+=(--sound-check en)
  shift
fi
[ $# -gt 0 ] || { echo "Name a language as well: pl, en or tr"; exit 2; }
routes=()
for language in "$@"; do
  case "$language" in
    pl | en) routes+=(--route "$language=cohere-transcribe-2") ;;
    tr) routes+=(--route "tr=bitig-large-v1@ctranslate2") ;;
    *) echo "Unknown language: $language (use pl, en or tr)"; exit 2 ;;
  esac
done

# The installed packages do not need the access to the repository that a codespace provides.
unset GITHUB_TOKEN GITHUB_CODESPACE_TOKEN
export HF_HUB_DISABLE_TELEMETRY=1

echo "Machine: $(nproc) cores, $(free -g | awk '/^Mem/ {print $2}') GB of memory, $(df -BG --output=avail . | tail -1 | tr -d ' ') free on the disk"
command -v uv > /dev/null || python3 -m pip install --quiet --user "uv==$UV_VERSION"
command -v uv > /dev/null || export PATH="$HOME/.local/bin:$PATH"

echo "1/2 Installing the packages (a few minutes the first time) ..."
uv sync --quiet --locked --extra asr --no-dev
uv pip install --quiet --constraint requirements/notebook-constraints.txt --requirement requirements/engines.txt

echo "2/2 Downloading and loading the model. The address of the page appears when it can be used ..."
exec uv run --no-sync python -m polyglotspeech serve "${routes[@]}" "${options[@]}"
