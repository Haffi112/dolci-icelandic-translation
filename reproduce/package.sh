#!/bin/bash
# The package step: recompute paper_stats/ from the two arms (auto/ and plain/), then the
# vowel-folding check, then the size and term numbers from the fresh output.
#
#   bash reproduce/package.sh [DATA] [OUT]      # DATA defaults to data/, OUT to outputs/
#   PARTS=2 bash reproduce/package.sh           # smoke test on the first 2 of the 128 main-run parts
#   PROCS=4 bash reproduce/package.sh           # worker processes (default 2)
#
# Needs `python3 reproduce/download.py --with-package` (or --package-parts N for a smoke test).
# CPU only. The full run took 38 minutes with 2 processes on a machine with 2 vCPUs and 4 GB of
# memory, and needs about 7 GB of disk (the 6.4 GB package and 0.5 GB of intermediate files).
# A smoke test does not reproduce the paper's numbers; check.py says so.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${1:-data}; OUT=${2:-outputs}; PROCS=${PROCS:-2}; PARTS=${PARTS:-128}
STATS=$OUT/paper_stats
mkdir -p "$STATS"

# 1. the package files are the published ones
python3 reproduce/verify_package.py "$DATA" --parts "$PARTS"

# 2. with PARTS < 128, read the first PARTS main-run parts (and all of the plain arm)
PKG=$DATA
if [ "$PARTS" -lt 128 ]; then
  PKG=$(mktemp -d); mkdir "$PKG/auto"; ln -s "$(cd "$DATA" && pwd)/plain" "$PKG/plain"
  for i in $(seq 0 $((PARTS - 1))); do
    f=$(printf "part-%04d.jsonl.gz" "$i"); ln -s "$(cd "$DATA" && pwd)/auto/$f" "$PKG/auto/$f"
  done
  echo "smoke test on $PARTS of 128 parts"
fi

echo "$PARTS" > "$STATS/parts.txt"
python3 paper/scripts/paper_stats.py --pkg "$PKG" --out "$STATS" --procs "$PROCS" --parts "$PARTS" > "$STATS/paper_stats.log" 2>&1
python3 paper/scripts/paper_tables.py "$STATS" > "$STATS/paper_tables.txt"
python3 paper/scripts/fold_check.py --pkg "$PKG" --plain "$STATS/plain_by_part" --out "$STATS/fold_check.json" \
  --procs "$PROCS" > "$STATS/fold_check.log" 2>&1
python3 reproduce/terms_numbers.py --data "$DATA" --out "$OUT" --stats "$STATS"
if [ "$PARTS" -lt 128 ]; then rm -rf "$PKG"; fi
echo "done: $STATS"
