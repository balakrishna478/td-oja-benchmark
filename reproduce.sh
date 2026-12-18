#!/usr/bin/env sh
# Usage: ./reproduce.sh [--rerun]
set -e
cd "$(dirname "$0")"
if [ "$1" = "--rerun" ]; then
  python3 run_experiments.py
  python3 run_small_b.py 0.25 0.4 0.656
  python3 run_long_horizon.py
  python3 run_cov_baseline.py 20 60
fi
python3 verify_constants.py
python3 analyze.py > /dev/null && echo "wrote results/summary.txt, results/summary.json, figures/*.png"
python3 analyze_basin.py
python3 analyze_slope_gap.py
python3 analyze_a60_a100.py
python3 analyze_small_b.py
python3 analyze_cov_baseline.py
