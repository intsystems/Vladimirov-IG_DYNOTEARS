#!/usr/bin/env bash
set -euo pipefail
python -m pytest
python -m ig_dynotears.experiments.smoke
python -m ig_dynotears.experiments.run_causaldynamics --help >/dev/null
python -m ig_dynotears.experiments.run_timegraph --help >/dev/null
python -m ig_dynotears.experiments.run_baseline_comparison --help >/dev/null
