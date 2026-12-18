#!/bin/bash
# JARVIS-Leaderboard contribution: reproduces AI-AtomGen-stem_a-c2db-test-mae.csv.zip
# by running the full pipeline from scratch (see ../run.sh and ../README.md).
set -euo pipefail
cd "$(dirname "$0")/.."
./run.sh
