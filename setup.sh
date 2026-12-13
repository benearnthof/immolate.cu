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

# additional performance improvements: shared hashing
nvcc -O2 -std=c++17 --fmad=false -arch=native -DFILTER_FILE='"perkeo_observatory.cuh"' immolate.cu -o immolate

./regress.sh baseline # we now take 1.8B seeds for a spin as we have swapped character hashing order
./regress.sh check # should return 5505 matches

python3 bench.py ./immolate
# Top 10: (4090)
#   -g   512 -t  512   895.00 M seeds/s
#   -g   512 -t   96   893.64 M seeds/s
#   -g  1024 -t   64   893.60 M seeds/s
#   -g   768 -t   64   893.48 M seeds/s
#   -g   128 -t  384   893.39 M seeds/s
#   -g   128 -t  512   893.07 M seeds/s
#   -g  1024 -t   32   892.45 M seeds/s
#   -g   512 -t   64   891.60 M seeds/s
#   -g   512 -t  128   891.37 M seeds/s
#   -g  1536 -t   32   890.12 M seeds/s

# after bitset tweak
# Top 10:
#   -g  1024 -t  384   898.95 M seeds/s
#   -g   768 -t  512   898.51 M seeds/s
#   -g  8192 -t  384   898.42 M seeds/s
#   -g  1536 -t   32   898.22 M seeds/s
#   -g  4096 -t  192   897.96 M seeds/s
#   -g  2048 -t  128   897.94 M seeds/s
#   -g   512 -t  512   897.82 M seeds/s
#   -g  1536 -t  512   897.51 M seeds/s
#   -g  1024 -t   32   897.30 M seeds/s
#   -g   512 -t   64   897.21 M seeds/s

# it seems the bottleneck is now the mutlti stage nature of the filters themselves.
# some more quick tests on H200, then I'll take a look at individual filters.

# H200
# top 3 before: 
#   -g  4096 -t  256  1647.23 M seeds/s
#   -g  4096 -t  128  1641.00 M seeds/s
#   -g  2048 -t  256  1621.34 M seeds/s
# top 10 after both tweaks
# Top 10:
#   -g  8192 -t  128  2164.17 M seeds/s
#   -g  8192 -t  256  2159.39 M seeds/s
#   -g  8192 -t  192  2157.65 M seeds/s
#   -g  8192 -t   96  2146.86 M seeds/s
#   -g  4096 -t  192  2146.84 M seeds/s
#   -g  2048 -t  384  2143.29 M seeds/s
#   -g  4096 -t  256  2138.29 M seeds/s
#   -g  8192 -t  384  2124.27 M seeds/s
#   -g  4096 -t   96  2122.69 M seeds/s
#   -g  4096 -t  384  2121.39 M seeds/s

# staged kernel tests 
# 4090
FILTER=perkeo_observatory bash run_bench.sh # baseline
Top 10:
  -g  4096 -t  256  1037.36 M seeds/s
  -g  4096 -t   64  1035.94 M seeds/s
  -g  4096 -t  128  1035.39 M seeds/s
  -g   128 -t  512  1034.08 M seeds/s
  -g  4096 -t  512  1033.90 M seeds/s
  -g   256 -t  512  1033.86 M seeds/s
  -g  1024 -t  256  1033.53 M seeds/s
  -g  2048 -t  256  1033.38 M seeds/s
  -g   512 -t  256  1033.35 M seeds/s
  -g   512 -t  512  1033.14 M seeds/s

# 4090
FILTER=perkeo_observatory_staged bash run_bench.sh   # staged
Top 10:
  -g  4096 -t  512  1672.96 M seeds/s
  -g  4096 -t  256  1670.20 M seeds/s
  -g  2048 -t  512  1667.88 M seeds/s
  -g  4096 -t  128  1665.60 M seeds/s
  -g  2048 -t  256  1665.06 M seeds/s
  -g  1024 -t  512  1662.90 M seeds/s
  -g  2048 -t   64  1655.19 M seeds/s
  -g  4096 -t   64  1653.51 M seeds/s
  -g  1024 -t  128  1653.38 M seeds/s
  -g  1024 -t  256  1648.24 M seeds/s

for b in 50000000 200000000 500000000 1000000000; do echo "b=$b"; ./immolate -n 10000000000 -c 2 -g 4096 -t 512 -b $b | grep Done; done
# batch size makes less than 3% of a difference, fine for now

# after hardcoding a specialized kernel for stage 1 of the perkeo-observatory filter:
FILTER=perkeo_observatory_staged bash run_bench.sh
Top 10:
  -g  4096 -t  512  2027.12 M seeds/s
  -g  4096 -t  256  2023.74 M seeds/s
  -g  2048 -t  512  2022.43 M seeds/s
  -g  4096 -t  128  2018.91 M seeds/s
  -g  2048 -t  256  2017.87 M seeds/s
  -g  1024 -t  512  2015.28 M seeds/s
  -g  2048 -t   64  2006.26 M seeds/s
  -g  4096 -t   64  2000.01 M seeds/s
  -g  1024 -t  128  1998.94 M seeds/s
  -g  2048 -t  128  1993.56 M seeds/s

# quick check to see if RNG or pseudohash requires more work (really should be using nsight compute xd)
rm -rf /tmp/probe && mkdir /tmp/probe && cp immolate.cu *.cuh /tmp/probe/
sed -i 's/i < 10; i++) lr_next/i < 0; i++) lr_next/' /tmp/probe/util.cuh
nvcc -O2 -std=c++17 --fmad=false -arch=native -DFILTER_FILE='"perkeo_observatory_staged.cuh"' /tmp/probe/immolate.cu -o /tmp/probe/immolate
/tmp/probe/immolate -n 20000000000 -c 2 -g 4096 -t 512
./immolate -n 20000000000 -c 2 -g 4096 -t 512

# checking hand coded hashing
cp immolate /tmp/immolate_prev
git apply hash_trunc_kernel1.patch
FILTER=perkeo_observatory_staged bash run_bench.sh
for i in 1 2 3; do for b in /tmp/immolate_prev ./immolate; do echo $b; $b -n 20000000000 -c 2 -g 4096 -t 512 | grep Done; done; done

# custom hashing leads to another 3.6% gain
Top 10:
  -g  4096 -t  512  2104.00 M seeds/s
  -g  4096 -t  256  2100.32 M seeds/s
  -g  2048 -t  512  2098.19 M seeds/s
  -g  4096 -t  128  2094.97 M seeds/s
  -g  2048 -t  256  2092.69 M seeds/s
  -g  1024 -t  512  2089.53 M seeds/s
  -g  2048 -t   64  2084.08 M seeds/s
  -g  4096 -t   64  2075.76 M seeds/s
  -g  1024 -t  128  2073.60 M seeds/s
  -g  2048 -t  128  2068.13 M seeds/s

# This outperforms the unmodified searcher on H200 and almost matches the tweaked H200 performance without specialized kernels. 
# Very impressive.
# Testing on H200 next
Top 10:
  -g  4096 -t  512  17945.44 M seeds/s
  -g  2048 -t  512  17892.75 M seeds/s
  -g  4096 -t  256  17771.82 M seeds/s
  -g  1024 -t  512  17525.82 M seeds/s
  -g  2048 -t  256  17515.44 M seeds/s
  -g  4096 -t  128  17439.64 M seeds/s
  -g   512 -t  512  16986.30 M seeds/s
  -g  4096 -t   64  16782.23 M seeds/s
  -g  1024 -t  256  16713.51 M seeds/s
  -g  2048 -t  128  16629.43 M seeds/s

# Jesus Christ

# another quick probe
rm -rf /tmp/probe && mkdir /tmp/probe && cp immolate.cu *.cuh /tmp/probe/
sed -i 's/i < 10; i++) lr_next/i < 0; i++) lr_next/' /tmp/probe/util.cuh
nvcc -O2 -std=c++17 --fmad=false -arch=native -DFILTER_FILE='"perkeo_observatory_staged.cuh"' /tmp/probe/immolate.cu -o /tmp/probe/immolate
for b in /tmp/probe/immolate ./immolate; do echo $b; $b -n 200000000000 -c 2 -g 4096 -t 512 | grep -E "Stage|Done"; done

Stage survivors: 6249894895 after Telescope, 201586309 after Observatory
Done in 7.489124s
./immolate
Stage survivors: 6249937878 after Telescope, 201613080 after Observatory
Done in 10.933719s

# on the H200 we do see noticable improvements in performance when only keeping required bits.
# this might be the last change for now. 

# adding the needed bits only kernel
# git apply -R bits_only_draw_kernel1.patch
FILTER=perkeo_observatory_staged bash run_bench.sh
# results without bit hack show slight improvement to prior run, this is why we test on the same machine
Top 10:
  -g  4096 -t  256  18105.57 M seeds/s
  -g  4096 -t  512  18014.99 M seeds/s
  -g  2048 -t  512  17976.73 M seeds/s
  -g  1024 -t  512  17662.51 M seeds/s
  -g  2048 -t  256  17594.22 M seeds/s
  -g  4096 -t  128  17517.10 M seeds/s
  -g   512 -t  512  17063.16 M seeds/s
  -g  4096 -t   64  16887.04 M seeds/s
  -g  1024 -t  256  16788.74 M seeds/s
  -g  2048 -t  128  16700.98 M seeds/s

# now applying the patch and running the benchmark again
git apply bits_only_draw_kernel1.patch
cp immolate /tmp/immolate_prev
FILTER=perkeo_observatory_staged bash run_bench.sh
Top 10:
  -g  2048 -t  512  21102.39 M seeds/s
  -g  4096 -t  512  21095.70 M seeds/s
  -g  4096 -t  256  21062.57 M seeds/s
  -g  1024 -t  512  20625.49 M seeds/s
  -g  2048 -t  256  20384.23 M seeds/s
  -g  4096 -t  128  20345.66 M seeds/s
  -g   512 -t  512  19866.46 M seeds/s
  -g  4096 -t   64  19573.64 M seeds/s
  -g  1024 -t  256  19394.14 M seeds/s
  -g  2048 -t  128  19305.23 M seeds/s

for i in 1 2 3; do for b in /tmp/immolate_prev ./immolate; do echo $b; $b -n 200000000000 -c 2 -g 4096 -t 512 | grep Done; done; done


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
  