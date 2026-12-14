#!/usr/bin/env bash
# run_bench.sh - build, verify and benchmark immolate on the current machine.
#
#   git clone <repo> && cd <repo> && bash run_bench.sh
#
# Steps: build for the installed GPU -> regression check against tests/ -> calibrate the
# run length -> launch-config grid search -> save results under results/ (commit them back).
#
# Env overrides:
#   FILTER=perkeo_observatory   filter header to compile (without .cuh), e.g. speedrun_lean
#   CUTOFF=2                    -c passed to the binary; must exceed every possible score so nothing
#                               prints (perkeo: 2, speedrun filters: 500)
#   TARGET_S=2                  target seconds per benchmark run (kept constant across GPUs)
#   REPEATS=2                   repeats per configuration (best is kept)
#   FULL=1                      use bench.py's full default grid instead of the quick grid
#   SKIP_BUILD=1 SKIP_REGRESS=1 skip those steps
set -euo pipefail
cd "$(dirname "$0")"

FILTER=${FILTER:-perkeo_observatory}
# speedrun scores are cash amounts, so their "print nothing" cutoff is higher
[[ "$FILTER" == speedrun* ]] && CUTOFF=${CUTOFF:-500}
CUTOFF=${CUTOFF:-2}
TARGET_S=${TARGET_S:-2}
REPEATS=${REPEATS:-2}
FULL=${FULL:-0}
SKIP_BUILD=${SKIP_BUILD:-0}
SKIP_REGRESS=${SKIP_REGRESS:-0}
POOL=2318107019761

command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: no NVIDIA driver/GPU visible."; exit 1; }
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_' | tr -cd 'A-Za-z0-9_-')
OUT=results
mkdir -p "$OUT"
echo "== GPU: $GPU"
nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.sm,driver_version --format=csv > "$OUT/${GPU}_${FILTER}_info.txt" 2>/dev/null || nvidia-smi -L > "$OUT/${GPU}_${FILTER}_info.txt"
cat "$OUT/${GPU}_${FILTER}_info.txt"

# ---------------------------------------------------------------- build
if [ "$SKIP_BUILD" != 1 ]; then
    if ! command -v nvcc >/dev/null; then
        echo "nvcc not found. Use a CUDA *devel* image/template (CUDA 12.x). Note: Ubuntu's apt package"
        echo "'nvidia-cuda-toolkit' is too old for Hopper (sm_90) - do not use it for H100."
        exit 1
    fi
    nvcc --version | tail -2
    echo "== building ($FILTER)"
    nvcc -O2 -std=c++17 --fmad=false -arch=native -Xptxas -v \
         -DFILTER_FILE="\"${FILTER}.cuh\"" immolate.cu -o immolate > "$OUT/${GPU}_${FILTER}_build.txt" 2>&1 \
        || { cat "$OUT/${GPU}_${FILTER}_build.txt"; echo "BUILD FAILED"; exit 1; }
    grep -E "registers|stack|spill" "$OUT/${GPU}_${FILTER}_build.txt" || true
fi
[ -x ./immolate ] || { echo "./immolate missing"; exit 1; }

# ---------------------------------------------------------------- correctness
REF=tests/perkeo_observatory_n1892332261.txt
if [ "$SKIP_REGRESS" != 1 ] && [[ "$FILTER" == perkeo_observatory* ]] && [ -f "$REF" ]; then
    echo "== regression check"
    G=256 T=256 bash ./regress.sh check ./immolate \
        || { echo "REGRESSION FAILED - do not trust any numbers from this build"; exit 1; }
elif [ "$SKIP_REGRESS" != 1 ] && [[ "$FILTER" == speedrun* ]] && [ -f tests/speedrun_n1892332261.txt ]; then
    # The cutoff normally rises during a search, which makes the output depend on timing,
    # so the check uses a second build with the cutoff held fixed.
    echo "== regression check (fixed cutoff build)"
    nvcc -O2 -std=c++17 --fmad=false -arch=native -DFIXED_FILTER_CUTOFF \
         -DFILTER_FILE="\"${FILTER}.cuh\"" immolate.cu -o immolate_regress
    NAME=speedrun REF_CUTOFF=5 G=256 T=256 bash ./regress.sh check ./immolate_regress \
        || { echo "REGRESSION FAILED - do not trust any numbers from this build"; exit 1; }
else
    echo "== regression check skipped"
fi

# ---------------------------------------------------------------- calibrate run length
# Fast GPUs finish a fixed -n in milliseconds, where launch overhead would dominate.
# Measure the rate once and size -n so every run takes about TARGET_S seconds.
echo "== calibrating"
CAL=$(./immolate -n 1000000000 -c "$CUTOFF" -g 256 -t 256 | sed -n 's/^Done in \([0-9.]*\)s.*/\1/p')
[ -n "$CAL" ] || { echo "could not parse calibration run"; exit 1; }
N=$(python3 -c "
rate = 1e9 / max(float('$CAL'), 1e-3)
n = int(rate * $TARGET_S)
print(min(max(n, 100_000_000), $POOL))")
echo "calibration: 1e9 seeds in ${CAL}s -> using -n $N per run"

# ---------------------------------------------------------------- benchmark
echo "== benchmark grid"
if [ "$FULL" = 1 ]; then
    GRID=()
else
    GRID=(--blocks 128 256 512 1024 2048 4096 --threads 64 128 256 512)
fi
python3 bench.py ./immolate -n "$N" -r "$REPEATS" -c "$CUTOFF" "${GRID[@]}" | tee "$OUT/${GPU}_${FILTER}_bench.txt"
cp bench_results.csv "$OUT/${GPU}_${FILTER}_bench.csv"

echo
echo "== done. Results in $OUT/ (reference: RTX 4090 ~ 598 M seeds/s)"
echo "   commit them: git add $OUT && git commit -m 'bench: $GPU $FILTER' && git push"
