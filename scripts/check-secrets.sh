#!/usr/bin/env bash
# Looks for secrets and personal data before a push. Needs only git and grep, no Python.
#
#   bash scripts/check-secrets.sh [BASE]     (BASE defaults to origin/main)
#
# Checks all tracked files, every line added by a commit in BASE..HEAD (also if a later commit
# removed it), and the e-mail addresses of those commits. It finds known patterns only.
set -euo pipefail

base="${1:-origin/main}"
patterns='hf_[A-Za-z0-9]{30,}'
patterns+='|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}'
patterns+='|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|sk-[A-Za-z0-9_-]{32,}'
patterns+='|-----BEGIN [A-Z ]*PRIVATE KEY'
patterns+='|[A-Za-z0-9._%+-]+@(gmail|googlemail|outlook|hotmail|yahoo|icloud)\.[a-z]+'
patterns+='|[A-Za-z]:[\\/]+Users[\\/]+[A-Za-z0-9]+'
found=0

# Only the place is printed, never the match itself: CI logs are public.
if git grep -lIE -e "$patterns"; then
  echo "The files above contain a possible secret or personal data." >&2
  found=1
fi

commits="$(git rev-list "$base..HEAD")"
for commit in $commits; do
  added="$(git show --format=%B --unified=0 --no-color "$commit" | grep -E '^([^-]|$)' || true)"
  if grep -qE -e "$patterns" <<<"$added"; then
    echo "Commit $commit contains a possible secret or personal data." >&2
    found=1
  fi
done

if [ -n "$commits" ] &&
  git log --no-merges --format='%ae%n%ce' "$base..HEAD" | grep -qvE '(@users\.noreply\.|^noreply@)github\.com$'; then
  echo "A commit uses an e-mail address other than a GitHub noreply address." >&2
  found=1
fi

if [ "$found" -eq 0 ]; then
  echo "No secrets found in the tracked files and in $(wc -w <<<"$commits") commits since $base."
fi
exit "$found"
