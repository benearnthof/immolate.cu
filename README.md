# immolate.cu

A high performance CUDA seed searcher for Balatro. This project started off as a CUDA port of the [Immolate](https://github.com/SpectralPack/Immolate) Balatro seed searcher implemented in OpenCL. After seeing performance improvements added on top of the base version in [this pull request](https://github.com/SpectralPack/Immolate/pull/65) I got inspired to squeeze out as much performance as possible and, as it turns out, there are substantial gains to be had when tweaking individual filters. This implementation targets Balatro version 1.0.1f. Currently only the "Perkeo-Observatory" and "Speedrun" filters are implemented. 

## Performance
I added a bunch of improvements to the base searcher itself, these are outlined in the pull request linked above. On top of this I added filter-specific performance tweaks, which are outlined in this section.
In general, I tested each change on my 4090 first, before then benchmarking on a 1xH200 virtual machine. It needs to be noted that the 4090 is quite limited in FP64 performance when compared to later generation GPUs like the H200 (where the latter delivers between 23- and 26x the raw FP64 throughput on paper). Meaning that, naturally, it is harder to gauge directly which tweaks might lead to the biggest improvements when testing on local hardware vs rented enterprise GPUs.  

### General Setup
The library is compiled with 
```bash
nvcc -O2 -std=c++17 --fmad=false -arch=native
```
for each GPU. `--fmad=false` is here required, as the Lua pseudo hash and RNG implementation round every multiply and add operation separately, thus fused multiply-add operations would lead to incorrect outputs. Results are presented as millions of seeds per second with the best launch settings found by a quick grid search. Some filters benefit massively from increased grid size, this heavily depends on each stage. Results are preliminary, I'll run exhaustive benchmarks after all filters have been ported. Also I still need to establish the OpenCL baseline which would make these results more informative of course.

#### Results 

| Filter | OpenCL | RTX 4090 | H200 |
|---|---|---|---|
| Perkeo-Observatory |---| 334.21 | 3707.95 |
| Speedrun |---| 494.91 M | 17320.35 |


## Benchmarks
After some minor performance tweaks (see setup.sh) benchmarks on a 1xH200 SXM machine yielded about 1.647e9 seeds per second.  
The total number of valid seeds in Balatro is 2.318e12 (check https://balatrowiki.org/w/Seed) so assuming perfect parallelism on an 8xH200 instance would allow us to search through the entire seed space in about (2.318e12 / (1.647e9 * 8)) = 176 seconds. At current spot prices this would cost us about $2.15. This depends, of course, on the chosen filter. We only tested the `perkeo_observatory` filter so far and confirmed correctness with https://miaklwalker.github.io/Blueprint. 
### Update
After adding slight performance tweaks to the searcher itself and implementing a custom multi stage kernel for the Perkeo-Observatory filter we are now limited by double-precision throughput on the 4090. With an added custom hashing implementation, yielding another ~3.6% increase in throughput we get the following maximum seed per second values on 4090 and H200 respectively:
```bash
RTX 4090     -g  4096 -t  512  2104.00 M seeds/s
H200         -g  4096 -t  512  17945.44 M seeds/s
```
A quick test revealed that this is not the ceiling yet, computing only needed bits for this custom kernel might lead to further improvements in throughput. 
On a single H200 this crunches through 2.318e12 seeds in roughly 130 seconds.

Update: We now tested the "speedrun" filter with performance tweaks mentioned in https://github.com/SpectralPack/Immolate/pull/65 and obtained the following results:  
```bash
git clone https://github.com/benearnthof/immolate.cu.git && cd immolate.cu  
# plain port
nvcc -O2 -std=c++17 --fmad=false -arch=native -DFILTER_FILE='"speedrun.cuh"' immolate.cu -o immolate_speedrun
# lean variant with performance tweaks from this PR
nvcc -O2 -std=c++17 --fmad=false -arch=native -DFILTER_FILE='"speedrun_lean.cuh"' immolate.cu -o immolate_speedrun_lean

./immolate_speedrun -n 1000000000 -c 500 -g 256 -t 192 # Done in 16.599223s
./immolate_speedrun_lean -n 1000000000 -c 500 -g 256 -t 192 # Done in 8.556833s
```
Running this after a short grid search for good launch parameters on an H200 finished the test in under 3.5 seconds: 
```bash
./immolate_speedrun_lean -n 1000000000 -c 500 -g 4096 -t 128 # Done in 3.398676s
```
Searching over the entire seed space on an 8xH200 instance would take around 16.5 minutes for this filter at an estimated cost of  
```bash
((((2.318e12 / (0.293e9 * 8)) / 60)) / 60) * $42.33
```
$11.63.  


## Files

| File | Port of | Purpose |
|---|---|---|
| `util.cuh` | `util.cl` | text helpers, pseudohash, Lua-compatible RNG |
| `seed.cuh` | `seed.cl` | seed representation and skipping |
| `search.cuh` | `search.cl` | per-thread search loop, 35 sibling seeds per work unit |
| `items.cuh` | `items.cl` | item enums, structs and lists |
| `cache.cuh` | `cache.cl` | RNG node cache and node names |
| `instance.cuh` | `instance.cl` | game instance, RNG access, locks |
| `functions.cuh` | `functions.cl` | item generation helpers used by filters |
| `perkeo_observatory.cuh` | `perkeo_observatory.cl` | example filter |
| `immolate.cu` | `immolate.c` + `search.cl` | search kernel and host program |

## Requirements

- NVIDIA GPU and the CUDA Toolkit (`nvcc`)
- CMake >= 3.24 (only for the CMake build)

## Build

### CMake

```sh
cmake -B build -DFILTER=perkeo_observatory
cmake --build build
./build/Immolate -h
```

`CUDA_ARCHITECTURES native` builds for the GPU installed in the machine. To target another GPU,
override it, e.g. `-DCMAKE_CUDA_ARCHITECTURES=89` for an RTX 4090.

### Plain nvcc

```sh
nvcc -O2 -std=c++14 --fmad=false -arch=sm_89 \
     -DFILTER_FILE='"perkeo_observatory.cuh"' \
     immolate.cu -o immolate
```

Use the `sm_XX` that matches your GPU (4090: `sm_89`, 3090: `sm_86`, A100: `sm_80`, H100: `sm_90`).

> **`--fmad=false` is required.** The pseudohash and Lua RNG rely on separately rounded double
> operations. Fused multiply-add changes the results and you will get wrong seeds.

## Run

```sh
./build/Immolate -n 100000000 -c 1
```

| Flag | Meaning |
|---|---|
| `-s <S>` | Starting seed (default: empty). `random` picks a random one. Seeds are searched by length, and within a length the first character varies fastest. |
| `-n <N>` | Number of seeds to search (default: full seed pool, 2318107019761). |
| `-c <C>` | Print seeds scoring at least C (default 1). |
| `-d <D>` | CUDA device ID (default 0). |
| `-g <G>` | Number of thread blocks (default 16). |
| `-t <T>` | Threads per block (default 128). |
| `--list_devices` | List CUDA devices. |
| `-h` | Help. |

Output is one line per match: `SEED (score)`.

## Quick sanity check

Searching from the empty seed should find, among others, these seeds (Telescope/Observatory
plus Perkeo):

```sh
./build/Immolate -n 200000 -c 1
# JVF2, 63R3
```

The kernel visits seeds in a strided order across threads, so the print order may differ.

## Writing your own filter

1. Create `my_filter.cuh` that includes `functions.cuh` and defines
   `__device__ inline i64 filter(instance* inst)`. Return a score; seeds with score >= cutoff are printed.
2. Build with `-DFILTER=my_filter` (CMake) or `-DFILTER_FILE='"my_filter.cuh"'` (nvcc).

See `perkeo_observatory.cuh` for an example.

## Known limitations

- The filter is chosen at build time; the OpenCL `-f` / `-p` options are not supported.
- Playing cards in the shop are not generated (same as upstream).
- Older-version and demo branches from the OpenCL code are dropped.
- Per-thread stack is set to 16 KB in `immolate.cu`; raise it if you get stack/memory errors with larger filters.
