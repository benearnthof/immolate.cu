// Perkeo + Observatory search as three kernels with survivor compaction.
//
//   stage 1: all seeds in a batch   -> ranks with Telescope in ante 1
//   stage 2: those ranks            -> ranks that also have Observatory in ante 2
//   stage 3: those ranks            -> print the ones with Perkeo
//
// Only the seed rank is passed between stages; later stages rebuild the instance.
// Build with -DFILTER_FILE='"perkeo_observatory_staged.cuh"'.
#pragma once
#include "cuda_check.cuh"
#include "perkeo_observatory.cuh"
#include "search.cuh"  // seed_unit()

#define HAS_STAGED_SEARCH

// The checks of filter() in perkeo_observatory.cuh, cut into stages. Keep the two in
// step. They are copied so that the baseline kernel stays untouched.

// ---------------------------------------------------------------------------
// Stage 1: Telescope is the ante 1 voucher.
//
// Specialized to the single RNG draw this takes, on the node "Voucher1": no instance,
// no node-name building, no cache. No voucher is locked at this point (init_locks()
// only locks bosses and tags for these arguments), so the draw is never rerolled.
// ---------------------------------------------------------------------------
constexpr int PO_VOUCHER1_LEN = 8;  // strlen("Voucher1")

// ph_step() with one change: the integer part of a + b is taken with trunc() instead of
// a round trip through i64. The result is bit for bit the same (a + b is far inside the
// i64 range for any nonzero num; num == 0 gives NaN either way).
__device__ __forceinline__ double po_ph_step(double num, char ch, int i) {
    double a = 1.1239285023 / num * ch * 3.141592653589793116;
    double b = 3.141592653589793116 * (i + 1);
    double int_part = trunc(a + b);
    double fract_part = fract(fract(a) + fract(b));
    return fract(int_part + fract_part);
}

// Hash state after seed characters len-1 .. 1, for a key of length klen before the
// seed. Shared by sibling seeds, which differ only in character 0.
__device__ __forceinline__ double po_hash_siblings(const seed& sd, int klen) {
    double num = 1;
    for (int j = sd.len - 1; j >= 1; j--) num = po_ph_step(num, SEEDCHARS[sd.data[j]], klen + j);
    return num;
}

// ---------------------------------------------------------------------------
// The voucher draw without running the generator.
//
// The pick is l_randint(1, 32), which is bits 47..51 of the 11th lr_next() output
// after seeding (10 warm-up calls, then the draw), plus 1. Each of the four state
// words evolves on its own using only shifts, ANDs and XORs, so every output bit is
// the parity of a fixed subset of the seeded state bits. Those subsets (masks) are
// worked out at compile time.
// ---------------------------------------------------------------------------
static_assert(NUM_CHARS == 35, "seed alphabet changed");

// 11 steps of one state word; the shift amounts are those of lr_next().
__host__ __device__ constexpr u64 po_advance_word(u64 z, int word) {
    const int a = word == 0 ? 31 : word == 1 ? 19 : word == 2 ? 24 : 21;
    const int b = word == 0 ? 45 : word == 1 ? 30 : word == 2 ? 48 : 39;
    const int c = word == 0 ? 1 : word == 1 ? 6 : word == 2 ? 9 : 17;
    const int d = word == 0 ? 18 : word == 1 ? 28 : word == 2 ? 7 : 8;
    for (int step = 0; step < 11; step++) z = (((z << a) ^ z) >> b) ^ ((z & (~0ULL << c)) << d);
    return z;
}

// Which seeded bits of state word `word` feed output bit `bit`.
__host__ __device__ constexpr u64 po_draw_mask(int word, int bit) {
    u64 mask = 0;
    for (int j = 0; j < 64; j++) mask |= ((po_advance_word(1ULL << j, word) >> bit) & 1ULL) << j;
    return mask;
}

template <int BIT>
__device__ __forceinline__ u32 po_draw_bit(const u64 state[4]) {
    constexpr u64 m0 = po_draw_mask(0, BIT), m1 = po_draw_mask(1, BIT);
    constexpr u64 m2 = po_draw_mask(2, BIT), m3 = po_draw_mask(3, BIT);
    const u64 x = (state[0] & m0) ^ (state[1] & m1) ^ (state[2] & m2) ^ (state[3] & m3);
    return __popcll(x) & 1u;
}

// Same as l_randint(randomseed(d), 1, 32) - 1.
__device__ __forceinline__ u32 po_first_draw_of_32(double d) {
    u64 state[4];
    u32 r = 0x11090601;
#pragma unroll
    for (int i = 0; i < 4; i++) {  // the seeding loop of randomseed()
        const u32 m = 1u << (r & 255);
        r >>= 8;
        d = d * 3.14159265358979323846;
        d = d + 2.7182818284590452354;
        dbllong v;
        v.d = d;
        if (v.ul < m) v.ul += m;
        state[i] = v.ul;
    }
    return po_draw_bit<47>(state) | (po_draw_bit<48>(state) << 1) | (po_draw_bit<49>(state) << 2) |
           (po_draw_bit<50>(state) << 3) | (po_draw_bit<51>(state) << 4);
}

// hashedSeed: pseudohash(seed). node: hash state after all seed characters for "Voucher1".
__device__ __forceinline__ bool po_voucher1_is_telescope(double hashedSeed, double node) {
    const char key[] = "Voucher1";
#pragma unroll
    for (int i = PO_VOUCHER1_LEN - 1; i >= 0; i--) node = po_ph_step(node, key[i], i);
    node = roundDigits(fract(node * 1.72431234 + 2.134453429141), 13);  // as get_node_child()
    // VOUCHERS[0] is the list length, 32.
    return VOUCHERS[po_first_draw_of_32((node + hashedSeed) / 2) + 1] == Telescope;
}

// Stage 2: after buying Telescope, Observatory is the ante 2 voucher.
__device__ __forceinline__ bool po_stage_observatory(instance* inst) {
    activate_voucher(inst, Telescope);
    return next_voucher(inst, 2) == Observatory;
}

// Stage 3: a Soul in one of the first packs gives Perkeo.
__device__ __forceinline__ bool po_stage_perkeo(instance* inst) {
    int antes[5] = {1, 1, 2, 2, 2};
    for (int i = 0; i < 5; i++) {
        pack _pack = pack_info(next_pack(inst, antes[i]));
        item cards[5];
        if (_pack.type == Arcana_Pack) {
            arcana_pack(cards, _pack.size, inst, antes[i]);
        } else if (_pack.type == Spectral_Pack) {
            spectral_pack(cards, _pack.size, inst, antes[i]);
        } else {
            continue;
        }
        for (int c = 0; c < _pack.size; c++) {
            if (cards[c] == The_Soul) {
                if (next_joker(inst, S_Soul, antes[i]) == Perkeo) return true;
            }
        }
    }
    return false;
}

// Append to a survivor list. The counter keeps counting past `cap` so that the
// host can detect an overflow.
__device__ inline void po_push(u64* out, u32* count, u32 cap, u64 rank) {
    const u32 slot = atomicAdd(count, 1u);
    if (slot < cap) out[slot] = rank;
}

// Same seed walk as search_thread().
__global__ void po_kernel_telescope(i64 first, i64 end, u64* out, u32* count, u32 cap) {
    const i64 gid = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    const i64 stride = (i64)gridDim.x * blockDim.x;
    const i64 last = seed_unit(end - 1);
    for (i64 u = seed_unit(first) + gid; u <= last; u += stride) {
        const i64 lo = u == 0 ? 0 : 1 + (u - 1) * NUM_CHARS;
        const int n = u == 0 ? 1 : NUM_CHARS;
        const seed sd = seed_from_rank(lo);
        const double hashed1 = po_hash_siblings(sd, 0);
        const double node1 = po_hash_siblings(sd, PO_VOUCHER1_LEN);
        for (int d = 0; d < n; d++) {
            if (lo + d < first || lo + d >= end) continue;  // partial first/last unit
            double hashedSeed = hashed1, node = node1;
            if (sd.len > 0) {  // character 0 is d; the empty seed has none
                hashedSeed = po_ph_step(hashedSeed, SEEDCHARS[d], 0);
                node = po_ph_step(node, SEEDCHARS[d], PO_VOUCHER1_LEN);
            }
            if (po_voucher1_is_telescope(hashedSeed, node)) po_push(out, count, cap, (u64)(lo + d));
        }
    }
}

__global__ void po_kernel_observatory(const u64* in, u32 n, u64* out, u32* count, u32 cap) {
    const u32 stride = gridDim.x * blockDim.x;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        instance inst;
        i_init(&inst, seed_from_rank((i64)in[i]));
        init_locks(&inst, 1, false, false);
        if (po_stage_observatory(&inst)) po_push(out, count, cap, in[i]);
    }
}

__global__ void po_kernel_perkeo(const u64* in, u32 n, i64 cutoff) {
    const u32 stride = gridDim.x * blockDim.x;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        seed sd = seed_from_rank((i64)in[i]);
        instance inst;
        i_init(&inst, sd);
        init_locks(&inst, 1, false, false);  // state left behind by the earlier checks
        activate_voucher(&inst, Telescope);
        const i64 score = po_stage_perkeo(&inst) ? 1 : 0;
        if (score >= cutoff) {
            text s_str = s_to_string(&sd);
            printf("%s (%lld)\n", s_str.str, score);
        }
    }
}

// Blocks needed for n items, at most `maxBlocks`.
static int po_blocks(u32 n, int maxBlocks, int threads) {
    const u32 needed = (n + threads - 1) / threads;
    return needed < (u32)maxBlocks ? (int)needed : maxBlocks;
}

// Read a survivor counter back, then reset it for the next batch.
static u32 po_take_count(u32* d_count, u32 cap) {
    u32 n = 0;
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&n, d_count, sizeof(n), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemset(d_count, 0, sizeof(u32)));
    if (n > cap) {
        fprintf(stderr, "Survivor buffer overflow (%u > %u): results would be incomplete.\n", n, cap);
        exit(EXIT_FAILURE);
    }
    return n;
}

// Searches ranks [first, end). batch = 0 picks 16 work units per thread.
static void staged_search(int blocks, int threads, i64 first, i64 end, i64 batch, i64 cutoff) {
    if (cutoff < 1) {
        fprintf(stderr, "The staged search only reports matches: -c must be at least 1.\n");
        exit(EXIT_FAILURE);
    }
    const i64 maxBatch = 1LL << 30;
    if (batch <= 0) batch = (i64)blocks * threads * NUM_CHARS * 16;
    if (batch > maxBatch) batch = maxBatch;

    // Stage 1 keeps about 1 in 32 seeds and stage 2 about 1 in 32 of those.
    // The buffers leave a wide margin on top.
    const u32 cap1 = (u32)(batch / 16) + 4096;
    const u32 cap2 = cap1 / 16 + 4096;

    u64 *d_list1 = NULL, *d_list2 = NULL;
    u32 *d_count1 = NULL, *d_count2 = NULL;
    CUDA_CHECK(cudaMalloc(&d_list1, (size_t)cap1 * sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&d_list2, (size_t)cap2 * sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&d_count1, sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_count2, sizeof(u32)));
    CUDA_CHECK(cudaMemset(d_count1, 0, sizeof(u32)));
    CUDA_CHECK(cudaMemset(d_count2, 0, sizeof(u32)));

    i64 total1 = 0, total2 = 0;
    for (i64 lo = first; lo < end;) {
        // End on a work unit boundary so no unit is split between batches.
        i64 hi = 1 + seed_unit(lo + batch - 1) * NUM_CHARS;
        if (hi > end) hi = end;

        po_kernel_telescope<<<blocks, threads>>>(lo, hi, d_list1, d_count1, cap1);
        const u32 n1 = po_take_count(d_count1, cap1);
        if (n1 > 0) {
            po_kernel_observatory<<<po_blocks(n1, blocks, threads), threads>>>(d_list1, n1, d_list2, d_count2, cap2);
            const u32 n2 = po_take_count(d_count2, cap2);
            if (n2 > 0) {
                po_kernel_perkeo<<<po_blocks(n2, blocks, threads), threads>>>(d_list2, n2, cutoff);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());  // also flushes device printf
            }
            total2 += n2;
        }
        total1 += n1;
        lo = hi;
    }

    printf("Stage survivors: %lld after Telescope, %lld after Observatory\n", total1, total2);

    CUDA_CHECK(cudaFree(d_list1));
    CUDA_CHECK(cudaFree(d_list2));
    CUDA_CHECK(cudaFree(d_count1));
    CUDA_CHECK(cudaFree(d_count2));
}
