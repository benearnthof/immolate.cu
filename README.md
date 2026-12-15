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
for each GPU. `--fmad=false` is here required, as the Lua pseudo hash and RNG implementation round every multiply and add operation separately, thus fused multiply-add operations would lead to incorrect outputs.  Some filters benefit massively from increased grid size, this heavily depends on each stage. Results are preliminary, I'll run exhaustive benchmarks after all filters have been ported. Also I still need to establish the OpenCL baseline which would make these results more informative of course. Results are presented as millions of seeds per second with the best launch settings found by a quick grid search. 

#### Results 

| Filter | OpenCL | RTX 4090 | H200 |
|---|---|---|---|
| Perkeo-Observatory |---| 334.21 | 3707.95 |
| Speedrun |---| 494.91 | 17320.35 |

### General Changes to the Searcher
These apply to every filter, individual before/after timings were not tested for each of them.
#### `--fmad=false`
As outlined above, this is required to match the Lua implementation.
#### In-place RNG node name building
Every RNG stream is named by a string such as `Voucher1_resample2` plus the seed, and its beginning state is the pseudohash of that string itself. The direct port of the OpenCL code built these strings from `text` values (256 bytes each) which were returned and concatenated by value. Each switch case thus created its own temporary value on the stack, leading to a massive kernel stack frame and a lot of unnecessary memory traffic.  
Before:  
```cpp
__device__ inline text type_str(int x) {
    switch (x) {
        case R_Joker_Common:   return init_text("Joker1", 6);
        case R_Joker_Uncommon: return init_text("Joker2", 6);
        // ... 40 more cases, each returning a 260-byte struct
    }
}
// get_node_child():
text phvalue = node_str(p.types[0], p.ids[0]);
for (int i = 1; i < p.depth; i++) phvalue = text_concat(phvalue, node_str(p.types[i], p.ids[i]));
phvalue = text_concat(phvalue, s_to_string(&inst->sd));
```
After:  
```cpp
__device__ inline void append_type_str(text* t, int x) {
    switch (x) {
        case R_Joker_Common:   text_append_cstr(t, "Joker1"); break;
        case R_Joker_Uncommon: text_append_cstr(t, "Joker2"); break;
        // ...
    }
}
// get_node_child():
text phvalue; phvalue.len = 0; phvalue.str[0] = '\0';
for (int i = 0; i < p.depth; i++) append_node_str(&phvalue, p.types[i], p.ids[i]);
```
`TEXT_MAX` was also decreased from 256 to 96, since the longest name + seed combination is about 50 characters long and `text` is materialized in every individual thread's stack. Wrappers returning text by value are kept for backwards compatibility & debugging. 

#### One 64-bit key per RNG cache node
The per-instance cache maps each node path (up to four type/value pairs) to the stream's running state. The original implementation compared pairs one by one like so: 
```cpp
typedef struct RNGInfo { ntype nodeTypes[4]; int nodeValues[4]; int depth; double rngState; } rnginfo;
for (int i = 0; i < c->nextFreeNode; i++) {
    if (p.depth != c->nodes[i].depth) continue;
    bool good = true;
    for (int n = 0; n < p.depth; n++)
        if (p.types[n] != c->nodes[i].nodeTypes[n] || p.ids[n] != c->nodes[i].nodeValues[n]) { good = false; break; }
    if (good) { node_id = i; break; }
}
```
Were we can improve upon by instead comparing only once per node (instead of up to 9 such comparisons in the worst case), and also decreasing the size of the cache array. This benefits performance as the instance is large and materialized in local memory.  
```cpp
typedef struct RNGInfo { u64 key; double rngState; } rnginfo;   // 16 bytes instead of 44

__device__ inline u64 node_key(const NodePath& p) {
    u64 k = (u64)p.depth;                                  // 3 bits
    for (int i = 0; i < p.depth; i++)
        k |= ((u64)p.types[i] | ((u64)p.ids[i] << 2)) << (3 + 10 * i);   // 2 bit type + 8 bit id each
    return k;
}
for (int i = 0; i < c->nextFreeNode; i++) if (c->nodes[i].key == key) { node_id = i; break; }
```

#### `i_init` zeroing
As noted by the pull request mentioned above, the old constructor zeroed the entire instance with `memset(&inst, 0, sizeof(inst))` and returned it by value like so: 
```cpp
__device__ inline instance i_new(seed s) {
    instance inst;
    memset(&inst, 0, sizeof(inst));          // locks, params, 64 cache nodes, rng ...
    inst.locked[0] = true;
    // ...
    return inst;                             // copy of the whole struct
}
instance inst = i_new(sd);
```
We can instead skip the cache array and RNG struct to remove most of these store operations, and instead initialize these in-place to avoid unnecessary copying operations. This only skips states that were written before every read, like so: 
```cpp
__device__ inline void i_init(instance* inst, seed s, ph_shared* ph = nullptr) {
    memset(&inst->locked, 0, sizeof(inst->locked));
    inst->locked[RETRY] = true;
    memset(inst->params.vouchers, 0, sizeof(inst->params.vouchers));
    inst->params.deckCards[0] = RETRY;       // only element 0 is read before written
    // cache nodes: never read while nextFreeNode == 0. rng: every draw reseeds it first.
    inst->rngCache.nextFreeNode = 0;
    // ...
}
instance inst; i_init(&inst, sd);
```
#### Locks as a bitset
`bool locked[ITEMS_END]` requires one byte per item and was cleared on every seed. We can instead get away with only one bit per item, behind a small wrapper so every call can stay unchanged. Before:
```cpp
bool locked[ITEMS_END];
```
After:
```cpp
typedef struct LockSet {
    u32 bits[(ITEMS_END + 31) / 32];
    struct Ref {
        u32* word; u32 mask;
        __device__ operator bool() const { return (*word & mask) != 0; }
        __device__ Ref& operator=(bool v) { if (v) *word |= mask; else *word &= ~mask; return *this; }
        __device__ Ref& operator=(const Ref& o) { return *this = static_cast<bool>(o); }
    };
    __device__ Ref operator[](int i) { return Ref{&bits[i >> 5], 1u << (i & 31)}; }
    __device__ bool operator[](int i) const { return (bits[i >> 5] >> (i & 31)) & 1u; }
} lock_set;
lock_set locked;                      // inst->locked[x] = true; if (inst->locked[x]) ... unchanged
```
This decreases memory footprint substantially. Note that the copy-assignment overload is needed. Without this trick `locked[a] = locked[b]` copies the proxy values instead of the flag.

#### Shared Hashing Between Sibling Seeds
The pseudohash function ingests strings backwards. For the string `key + seed` that means seed characters `len-1 .. 1` are first to be processed, then character zero, the key itself. The first part of this calculation only depends on the seed's characters 1 and up (and on the key's length itself). Because Balatro uses 35 alphanumeric characters (capital letters + numbers 1 through 9), we can thus share results of the hashing pseudohash step between 35 "sibling" seeds, i.e. the 35 seeds of the same length that differ only in character zero. The search order can thus be designed around this fact. Rank 0 is equivalent to the empty seed, where then seeds are traversed by length, with the first character varying fastest. This means that ranks `1+35k .. 35+35k` are siblings and allow each thread to perform operations on one batch of 35 seeds each.  
Before & after implementations compare like so:  
```cpp
// every stream hashes the entire name + seed
__device__ inline double pseudohash(const text& s) {
    double num = 1;
    for (int i = s.len - 1; i >= 0; i--) {
        double a = 1.1239285023 / num * s.str[i] * 3.141592653589793116;
        double b = 3.141592653589793116 * (i + 1);
        i64 int_part = (i64)(a + b);
        double fract_part = fract(fract(a) + fract(b));
        num = fract((double)int_part + fract_part);
    }
    return num;
}
```
```cpp
// splitting up the work in batches of 35 "siblings"
__device__ inline double ph_step(double num, char ch, int i) { /* one loop body, i = index in full string */ }

typedef struct PhShared { u64 valid; double state[PH_KEYLENS]; } ph_shared;   // bit k: state[k] filled

__device__ inline double seed_hash_state(instance* inst, int klen) {
    // ... if ph->valid has bit klen, reuse ph->state[klen]; else
    for (int j = s.len - 1; j >= 1; j--) num = ph_step(num, SEEDCHARS[s.data[j]], klen + j);
    // ... store it, then finish with this seed's own character 0:
    if (s.len > 0) num = ph_step(num, SEEDCHARS[s.data[0]], klen);
    return num;
}
// search_thread(): ph.valid = 0 once per work unit, then 35 seeds reuse it
```
For any 8-character seed, (which make up over 97% of the entire search space), 7 of 8 steps of every stream are shared by 35 seeds each. Seeds with the empty seed or partial units at the ends of the range are processed separately by the `lo + d < first || >= end` check. All in all, this leads to a substantial improvement in throughput.

#### Additional Changes
* Wall-clock timing uses `steady_clock` to avoid potential inconsistencies when waiting on the GPU.
* Stack limit has been forced to a fixed 16KiB via `cudaLimitStackSize` which should be sufficient for anything but extremely deep filters.
* Item lists and `SEEDCHARS` were moved over to `__constant__` memory.
* Regression tests and tooling, will probably clean this up before exhaustive benchmarks after the remaining filters have been ported.

### Filter Specific Performance 
This section outlines performance improvements for each specific filter. The general strategy is to implement staged filters, as, depending on the rarity of each desired event, the first filtering stage often performs more than 80% of the required work. Implementing stage-specific kernels should thus lead to potentially massive gains in throughput. 

#### Perkeo + Observatory
TODO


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
