#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

for f in $(ls [0-9][0-9]_*.py [0-9][0-9]_*.r 2>/dev/null | sort); do
    echo "=== $f ==="
    case "$f" in
        *.py) python "$f" ;;
        *.r)  Rscript "$f" ;;
    esac
done
