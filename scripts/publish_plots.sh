#!/usr/bin/env bash
# Publish the figures in plots/ to the `plots` branch, replacing what was there.
# The branch is always a single commit with no parent, so no old versions are kept.
#
#   ./publish_plots.sh            publish to origin
#   ./publish_plots.sh --force    publish even if already-published figures are missing
set -euo pipefail

branch=plots
remote=origin
force=0
[[ "${1:-}" == "--force" ]] && force=1

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

find plots -type f \( -name '*.png' -o -name '*.pdf' \) ! -path 'plots/diagnostics/*' \
    | LC_ALL=C sort > "$tmp/new"
[[ -s "$tmp/new" ]] || { echo "No figures found in plots/." >&2; exit 1; }

# Refuse to drop published figures, e.g. after a partial run or in a fresh clone
status=0
git ls-remote --exit-code --heads "$remote" "$branch" > /dev/null || status=$?
if [[ $status -eq 0 ]]; then
    git fetch --quiet --no-tags "$remote" "$branch"
    git -c core.quotePath=false ls-tree -r --name-only FETCH_HEAD -- plots \
        | LC_ALL=C sort > "$tmp/old"
    missing=$(LC_ALL=C comm -23 "$tmp/old" "$tmp/new")
    if [[ -n "$missing" && $force -eq 0 ]]; then
        echo "These published figures are missing locally:" >&2
        echo "$missing" >&2
        echo "Run all the scripts first, or use --force to remove them." >&2
        exit 1
    fi
elif [[ $status -ne 2 ]]; then   # 2 means the branch does not exist yet
    echo "Could not reach $remote." >&2
    exit 1
fi

source_commit=$(git rev-parse --short HEAD)
[[ -z "$(git status --porcelain)" ]] || source_commit="$source_commit with uncommitted changes"

# Build the commit in a temporary index, leaving the working tree and index alone
export GIT_INDEX_FILE="$tmp/index"
git update-index --add --stdin < "$tmp/new"
commit=$(git commit-tree "$(git write-tree)" -m "Figures from $source_commit")
git push --quiet --force "$remote" "$commit:refs/heads/$branch"

echo "Published $(wc -l < "$tmp/new" | tr -d ' ') figures to $remote/$branch."
