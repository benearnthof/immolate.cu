git clone https://github.com/benearnthof/immolate.cu.git
cd immolate.cu

nvidia-smi
nvcc --version      # needs the CUDA Toolkit; if missing: apt update && apt install -y nvidia-cuda-toolkit
cmake --version     # needs >= 3.24 for the CMake build

sed -i 's|CUDA_CHECK(cudaGetDeviceProperties(&p, d));|CUDA_CHECK(cudaGetDeviceProperties(\&p, d));\n                int clk_khz = 0;\n                CUDA_CHECK(cudaDeviceGetAttribute(\&clk_khz, cudaDevAttrClockRate, d));|' immolate.cu
sed -i 's|p.clockRate / 1000|clk_khz / 1000|' immolate.cu

nvcc -O2 -std=c++17 --fmad=false -arch=sm_89 \
     -DFILTER_FILE='"perkeo_observatory.cuh"' \
     immolate.cu -o immolate

./immolate --list_devices
./immolate -n 200000 -c 1 -g 512 -t 128

# Immolate (CUDA port) based on Beta v1.0.1f.1
# Starting searcher...
# 1KX3 (1)
# 5XW (1)
# 1H3U (1)
# Done in 0.073293s
# in such short runs kernel launch overhead dominates of course.

./immolate -n 1000000000 -c 1 -g 128 -t 64
# ...
# ILU5T8 (1)
# I4EM2R (1)
# IROSLD (1)
# Done in 6.848598s
# roughly 146.015.286 seeds per second!

# grid search to find optimal launch parameters
python3 bench.py ./immolate
# peaks at around 140M seeds/second on a 4090
# Top 3:
#   -g   128 -t   64   142.64 M seeds/s
#   -g   256 -t   32   142.02 M seeds/s
#   -g    64 -t   96   141.97 M seeds/s

bash profile.sh 128 64      # args: blocks, threads
# unfortunately nsight compute requires admin permissions for profiling which VMs do not provide us with.
cat /proc/driver/nvidia/params | grep -i ProfilingAdminOnly

./immolate -n 1000000000 -c 1 -g 128 -t 64

# to check correctness after changes we establish baseline via
./regress.sh baseline
# then compare to output after changes have been made via
./regress.sh check

# performance changes 
# util.cuh
# decrease from 256 to 96 bytes with in-place text_append_cstr and text_append_int.
# pseudohash takes argument by reference
# cache.cuh
# Name builders append into one caller-owned buffer instead of returning the full 260 byte text from every individual switch case.
# This should decrease the per case stack frame substantially.
# old by-value functions remain as wrappers
# instance.cuh
# each node is now a 16-byte entry, a packed 64-bit key plus RNG state, 
# decreased from 48 bytes. Lookup compares one integer per node instead of comparing depth, types, and ids one by one.
# immolate.cu
# i_init(&inst, seed) initializes the instance in place and skips zeroing the cache nodes, which are never read before being written to. 
# i_new is a wrapper now, also removed 16KB stack-limit setting since profiling revealed ~25KB stack frame anyway.

nvcc -O2 -std=c++17 --fmad=false -arch=sm_89 -Xptxas -v \
     -DFILTER_FILE='"perkeo_observatory.cuh"' immolate.cu -o immolate 2>&1 | grep -E "registers|stack|spill"

./regress.sh check

python3 bench.py ./immolate

# after these fixes we now obtain promising results
# Top 10:
#   -g   256 -t  192   598.63 M seeds/s
#   -g   768 -t  512   597.86 M seeds/s
#   -g   256 -t  256   597.31 M seeds/s
#   -g  1024 -t   32   596.90 M seeds/s
#   -g  8192 -t  256   596.85 M seeds/s
#   -g  1536 -t  512   596.69 M seeds/s
#   -g  1536 -t   32   596.69 M seeds/s
#   -g  8192 -t  192   596.51 M seeds/s
#   -g   768 -t   64   596.48 M seeds/s
#   -g  8192 -t  384   596.01 M seeds/s

# results of a quick benchmark on an 1xH200 instance
git clone https://github.com/benearnthof/immolate.cu.git && cd immolate.cu
bash run_bench.sh

# Top 10:
#   -g  4096 -t  256  1647.23 M seeds/s
#   -g  4096 -t  128  1641.00 M seeds/s
#   -g  2048 -t  256  1621.34 M seeds/s
#   -g  2048 -t  128  1578.36 M seeds/s
#   -g  4096 -t   64  1570.65 M seeds/s
#   -g  4096 -t  512  1570.03 M seeds/s
#   -g  2048 -t  512  1565.05 M seeds/s
#   -g   256 -t  512  1562.79 M seeds/s
#   -g  1024 -t  512  1562.37 M seeds/s
#   -g   512 -t  512  1547.73 M seeds/s

# to test the speedrun filter as mentioned in this pr: 
# https://github.com/SpectralPack/Immolate/pull/65

# plain port
nvcc -O2 -std=c++17 --fmad=false -arch=native -DFILTER_FILE='"speedrun.cuh"' immolate.cu -o immolate_speedrun
# lean variant with performance tweak from pr
nvcc -O2 -std=c++17 --fmad=false -arch=native -DFILTER_FILE='"speedrun_lean.cuh"' immolate.cu -o immolate_speedrun_lean

# 4090
./immolate_speedrun -n 1000000000 -c 500 -g 256 -t 192 # Done in 16.599223s
./immolate_speedrun_lean -n 1000000000 -c 500 -g 256 -t 192 # Done in 8.556833s
# the 4090 setup runs in 16.5 and 8.5 seconds respectively
# H200
./immolate_speedrun -n 1000000000 -c 500 -g 4096 -t 256 # Done in 10.403398s
./immolate_speedrun_lean -n 1000000000 -c 500 -g 4096 -t 256 # Done in 3.432023s

# benchmarking both speedrun filter implementations on 1xH200
FILTER=speedrun      CUTOFF=500 bash run_bench.sh
# Top 10:
#   -g  4096 -t  128    96.64 M seeds/s
#   -g  2048 -t  512    95.44 M seeds/s
#   -g  4096 -t  256    95.29 M seeds/s
#   -g  4096 -t  512    94.11 M seeds/s
#   -g  2048 -t  128    93.19 M seeds/s
#   -g  4096 -t   64    93.16 M seeds/s
#   -g  2048 -t  256    92.21 M seeds/s
#   -g  1024 -t  512    92.05 M seeds/s
#   -g  1024 -t  256    90.83 M seeds/s
#   -g   512 -t  512    90.69 M seeds/s


FILTER=speedrun_lean CUTOFF=500 bash run_bench.sh
# Top 10:
#   -g  4096 -t  128   293.65 M seeds/s
#   -g  4096 -t  256   289.59 M seeds/s
#   -g  2048 -t  512   288.81 M seeds/s
#   -g  4096 -t  512   287.96 M seeds/s
#   -g  1024 -t  512   285.16 M seeds/s
#   -g  2048 -t  128   283.69 M seeds/s
#   -g  4096 -t   64   283.43 M seeds/s
#   -g  2048 -t  256   281.12 M seeds/s
#   -g   512 -t  512   279.30 M seeds/s
#   -g  1024 -t  256   277.53 M seeds/s

# optimal parameters for a final test
./immolate_speedrun_lean -n 1000000000 -c 500 -g 4096 -t 128 # Done in 3.398676s

# removed benchmarks performed on incorrect kernel

# full space run
./immolate -c 1 -g 4096 -t 512 > perkeo_observatory_all.txt

## Update. I found two bugs related to how we check legendary jokers which resulted in incorrect seeds being printed.

git apply fix_legendary_and_vouchers.patch
FILTER=perkeo_observatory_staged bash run_bench.sh     # regression should PASS with 21465 seeds

Top 10:
  -g  4096 -t  512   302.98 M seeds/s
  -g  4096 -t  256   299.22 M seeds/s
  -g  2048 -t  256   298.82 M seeds/s
  -g  2048 -t  512   298.61 M seeds/s
  -g  1024 -t  512   298.54 M seeds/s
  -g  4096 -t  128   298.46 M seeds/s
  -g  1024 -t  256   297.82 M seeds/s
  -g   512 -t  512   296.83 M seeds/s
  -g  4096 -t   64   296.74 M seeds/s
  -g  2048 -t  128   296.66 M seeds/s

  # it seems our prior results were overly optimistic

git apply stage_timing.patch
nvcc -O2 -std=c++17 --fmad=false -arch=native -DFILTER_FILE='"perkeo_observatory_staged.cuh"' immolate.cu -o immolate
./immolate -n 2000000000 -c 2 -g 4096 -t 512 | grep Stage

Stage survivors: 125012432 after Telescope, 7814930 after Observatory
Stage times: 5.449s Telescope, 0.849s Observatory, 0.267s Perkeo

rm -rf /tmp/probe && mkdir /tmp/probe && cp immolate.cu *.cuh /tmp/probe/
sed -i 's/^#pragma unroll$/#pragma unroll 1/' /tmp/probe/perkeo_observatory_staged.cuh
nvcc -O2 -std=c++17 --fmad=false -arch=native -DFILTER_FILE='"perkeo_observatory_staged.cuh"' /tmp/probe/immolate.cu -o /tmp/probe/immolate
for b in ./immolate /tmp/probe/immolate; do echo $b; $b -n 2000000000 -c 2 -g 4096 -t 512 | grep "Stage times"; done

git apply specialized_kernel2.patch
nvcc -O2 -std=c++17 --fmad=false -arch=native -DFILTER_FILE='"perkeo_observatory_staged.cuh"' immolate.cu -o immolate
./immolate -n 2000000000 -c 2 -g 4096 -t 512 | grep Stage
bash regress.sh check ./immolate

# 4090
FILTER=perkeo_observatory_staged bash run_bench.sh 
Top 10:
  -g  4096 -t  256   334.21 M seeds/s
  -g  2048 -t  512   333.56 M seeds/s
  -g  4096 -t  512   331.31 M seeds/s
  -g  2048 -t  256   328.42 M seeds/s
  -g  1024 -t  512   327.45 M seeds/s
  -g  4096 -t  128   326.64 M seeds/s
  -g  1024 -t  256   325.79 M seeds/s
  -g  2048 -t  128   325.10 M seeds/s
  -g   256 -t  512   324.12 M seeds/s
  -g  4096 -t   64   323.70 M seeds/s

# H200
FILTER=perkeo_observatory_staged bash run_bench.sh 
Top 10:
  -g  4096 -t  512  3707.95 M seeds/s
  -g  4096 -t  128  3656.26 M seeds/s
  -g  4096 -t  256  3634.96 M seeds/s
  -g  2048 -t  512  3619.39 M seeds/s
  -g  1024 -t  512  3544.53 M seeds/s
  -g  4096 -t   64  3531.57 M seeds/s
  -g  2048 -t  128  3514.65 M seeds/s
  -g   512 -t  512  3512.63 M seeds/s
  -g  2048 -t  256  3507.60 M seeds/s
  -g  1024 -t  256  3459.53 M seeds/s
  
# staged kernel for speedrun filter
# 4090
FILTER=speedrun_lean bash run_bench.sh
Top 10:
  -g  4096 -t  256   153.91 M seeds/s
  -g  4096 -t  512   153.81 M seeds/s
  -g  2048 -t  512   153.81 M seeds/s
  -g   256 -t  512   153.75 M seeds/s
  -g   512 -t  128   153.72 M seeds/s
  -g   512 -t   64   153.71 M seeds/s
  -g   256 -t  128   153.71 M seeds/s
  -g   256 -t  256   153.67 M seeds/s
  -g  4096 -t   64   153.64 M seeds/s
  -g  2048 -t   64   153.58 M seeds/s

# 4090
FILTER=speedrun_staged bash run_bench.sh
Top 10:
  -g  4096 -t  512   491.01 M seeds/s
  -g  4096 -t  256   490.62 M seeds/s
  -g  2048 -t  512   489.78 M seeds/s
  -g  2048 -t  256   485.32 M seeds/s
  -g  1024 -t  512   484.95 M seeds/s
  -g  4096 -t  128   483.65 M seeds/s
  -g  1024 -t  256   480.15 M seeds/s
  -g   512 -t  512   478.90 M seeds/s
  -g  4096 -t   64   477.90 M seeds/s
  -g  2048 -t  128   477.27 M seeds/s
# very impressie results. The staged kernel on 4090 outperforms the lean kernel on H200.

# 4090
# after swapping to a staged kernel that only computes the 6 bits needed for joker filtering 
FILTER=speedrun_staged bash run_bench.sh
Top 10:
  -g  4096 -t  512   494.91 M seeds/s
  -g  4096 -t  256   494.42 M seeds/s
  -g  2048 -t  512   494.14 M seeds/s
  -g  2048 -t  256   491.13 M seeds/s
  -g  4096 -t  128   490.70 M seeds/s
  -g  1024 -t  512   490.56 M seeds/s
  -g  1024 -t  256   484.50 M seeds/s
  -g   512 -t  512   484.27 M seeds/s
  -g   256 -t  512   482.95 M seeds/s
  -g   512 -t  256   481.22 M seeds/s
# marginally better on 4090. 
# quick H200 test 
Top 10:
  -g  4096 -t  512  5787.44 M seeds/s
  -g  2048 -t  512  5694.63 M seeds/s
  -g  4096 -t  256  5626.65 M seeds/s
  -g  4096 -t  128  5582.20 M seeds/s
  -g  2048 -t  256  5581.17 M seeds/s
  -g  1024 -t  512  5540.85 M seeds/s
  -g   512 -t  512  5516.54 M seeds/s
  -g  4096 -t   64  5496.88 M seeds/s
  -g  1024 -t  256  5495.32 M seeds/s
  -g  2048 -t  128  5490.60 M seeds/s
# massive improvement
# grid size seems to have pretty crazy impact here
Top 10:
  -g 65536 -t  512  16461.00 M seeds/s
  -g 32768 -t 1024  15812.82 M seeds/s
  -g 65536 -t 1024  15797.80 M seeds/s
  -g 16384 -t 1024  12846.00 M seeds/s
  -g 32768 -t  512  12707.54 M seeds/s
  -g 65536 -t  256  11876.13 M seeds/s
  -g  8192 -t 1024  9567.33 M seeds/s
  -g 16384 -t  512  8878.15 M seeds/s
  -g 32768 -t  256  8786.01 M seeds/s
  -g  8192 -t  512  6815.50 M seeds/s

# after step 4 patch 
FILTER=speedrun_staged bash run_bench.sh
# showing a slight improvement on H200
Top 10:
  -g  4096 -t  512  6144.85 M seeds/s
  -g  2048 -t  512  6042.47 M seeds/s
  -g  4096 -t  256  6014.62 M seeds/s
  -g  4096 -t  128  5930.59 M seeds/s
  -g  2048 -t  256  5905.59 M seeds/s
  -g  1024 -t  512  5871.52 M seeds/s
  -g  2048 -t  128  5859.94 M seeds/s
  -g  4096 -t   64  5844.84 M seeds/s
  -g  1024 -t  256  5823.71 M seeds/s
  -g   512 -t  512  5813.66 M seeds/s


# quick test over larger grid sizes
python3 bench.py ./immolate -n 100000000000 -c 500 -r 2 \
    --blocks 8192 16384 32768 65536 --threads 256 512 1024 \
    | tee results/NVIDIA_H200_speedrun_staged_large_grid.txt

Top 10:
  -g 65536 -t  512  17320.35 M seeds/s
  -g 32768 -t 1024  16603.36 M seeds/s
  -g 65536 -t 1024  16574.36 M seeds/s
  -g 16384 -t 1024  13523.70 M seeds/s
  -g 32768 -t  512  13379.83 M seeds/s
  -g 65536 -t  256  12495.45 M seeds/s
  -g  8192 -t 1024  10021.33 M seeds/s
  -g 16384 -t  512  9335.81 M seeds/s
  -g 32768 -t  256  9248.15 M seeds/s
  -g 16384 -t  256  7158.38 M seeds/s



./immolate -n 100000000000 -c 500 -g 65536 -t 512
Stage survivors: 3305566024 after prefilter, 594342574 with Bull
Stage times: 4.614s prefilter, 0.556s shop, 0.601s tags
Done in 5.772525s

./immolate -n 100000000000 -c 500 -g 4096 -t 512 -b 134217728
Stage survivors: 3305566024 after prefilter, 594342574 with Bull
Stage times: 6.391s prefilter, 0.576s shop, 0.643s tags
Done in 7.611586s