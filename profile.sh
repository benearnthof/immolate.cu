#!/usr/bin/env bash
# Build with line info + register/spill report, then profile one kernel launch with Nsight Compute.
# Usage: ./profile.sh [blocks] [threads]
set -euo pipefail
G=${1:-512}
T=${2:-128}

# 1. Build with -lineinfo (source correlation) and -Xptxas -v (registers, stack, spills).
nvcc -O2 -std=c++17 --fmad=false -arch=sm_89 -lineinfo -Xptxas -v \
     -DFILTER_FILE='"perkeo_observatory.cuh"' \
     immolate.cu -o immolate_prof 2>&1 | tee ptxas_report.txt | grep -E "search|registers|stack|spill" || true

# 2. Profile one launch. ncu replays the kernel many times, so use a small -n.
#    -c 2 keeps device printf out of the way.
ncu --set full \
    --import-source yes \
    -k regex:search --launch-count 1 \
    -o profile \
    ./immolate_prof -n 20000000 -c 2 -g "$G" -t "$T"

# 3. Text summary of the most useful sections (the full report is profile.ncu-rep).
ncu --import profile.ncu-rep --page details \
    --section LaunchStats --section Occupancy --section WarpStateStats \
    --section MemoryWorkloadAnalysis --section SchedulerStats \
    | tee profile_summary.txt | head -150

echo
echo "Open profile.ncu-rep in the Nsight Compute GUI on your own machine for source-level views."
