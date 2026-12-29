#!/usr/bin/env bash
# Fails if a file that is newer than MARKER contains a WAV recording, as it is or in base64:
#
#   bash scripts/find-recordings.sh MARKER IGNORED_FOLDER [ROOT]
set -euo pipefail
marker=$1 ignored=$2 root=${3:-/}
# Not every folder of the system can be read, and files disappear while they are read.
found=$( { find "$root" \( -path /proc -o -path /sys -o -path /dev -o -path "$ignored" \) -prune -o -type f -newer "$marker" -print0 2>/dev/null || true; } \
  | xargs -0 -r env LC_ALL=C grep -laE 'RIFF.{4}WAVE|UklGR[A-Za-z0-9+/]{20}' 2>/dev/null || true)
[ -z "$found" ] || { printf 'A recording was stored:\n%s\n' "$found"; exit 1; }
echo "No recording was stored"
