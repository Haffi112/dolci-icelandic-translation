#!/bin/bash
# Every step that needs only the small download (about 110 MB; under a minute after it), then the check.
#   bash reproduce/all.sh [DATA] [OUT]
# Add the package step with `python3 reproduce/download.py --with-package && bash reproduce/package.sh`.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${1:-data}; OUT=${2:-outputs}
[ -f "$DATA/stats.json" ] || python3 reproduce/download.py --out "$DATA"
for step in run_numbers pilot_numbers judge_numbers terms_numbers; do
  python3 reproduce/$step.py --data "$DATA" --out "$OUT"
done
python3 reproduce/code_numbers.py --out "$OUT"
python3 reproduce/check.py --out "$OUT"
