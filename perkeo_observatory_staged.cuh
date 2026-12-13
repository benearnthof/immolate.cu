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

#include <chrono>

// The checks of filter() in perkeo_observatory.cuh, cut into stages. Keep the two in
// step. They are copied so that the baseline kernel stays untouched.

// ---------------------------------------------------------------------------
// Stage 1: Telescope is the ante 1 voucher.
//
// Specialized to the voucher draws: no instance, no node-name building, no cache.
// Upgraded vouchers cannot be offered yet, so a draw that picks one is rerolled from
// the node "Voucher1_resample2", then "_resample3", and so on, as next_voucher() does.
// Half of all draws are rerolled.
// ---------------------------------------------------------------------------
constexpr int PO_VOUCHER1_LEN = 8;   // strlen("Voucher1")
constexpr int PO_RESAMPLE_LEN = 17;  // strlen("Voucher1_resample"), before the number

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

// The voucher picked by a node whose hash state has been advanced over the whole name.
__device__ __forceinline__ item po_voucher_from_state(double hashedSeed, double node) {
    node = roundDigits(fract(node * 1.72431234 + 2.134453429141), 13);  // as get_node_child()
    // VOUCHERS[0] is the list length, 32.
    return VOUCHERS[po_first_draw_of_32((node + hashedSeed) / 2) + 1];
}

__device__ __forceinline__ bool po_is_upgrade(item voucher) {
    return (voucher - (V_BEGIN + 1)) % 2 == 1;
}

// First draw, node "Voucher<ANTE>". `node` is the hash state after all seed characters.
template <char ANTE>
__device__ __forceinline__ item po_voucher(double hashedSeed, double node) {
    const char key[] = {'V', 'o', 'u', 'c', 'h', 'e', 'r', ANTE};
#pragma unroll
    for (int i = PO_VOUCHER1_LEN - 1; i >= 0; i--) node = po_ph_step(node, key[i], i);
    return po_voucher_from_state(hashedSeed, node);
}

// Reroll, node "Voucher<ANTE>_resample<n>" with n from 2 to 99 (n = 100 has probability
// 2^-98). `node` is the hash state after all seed characters for that name's length.
template <char ANTE>
__device__ __forceinline__ item po_voucher_reroll(double hashedSeed, double node, int n) {
    const char key[] = {'V', 'o', 'u', 'c', 'h', 'e', 'r', ANTE, '_', 'r', 'e', 's', 'a', 'm', 'p', 'l', 'e'};
    if (n < 10) {
        node = po_ph_step(node, (char)('0' + n), PO_RESAMPLE_LEN);
    } else {
        node = po_ph_step(node, (char)('0' + n % 10), PO_RESAMPLE_LEN + 1);
        node = po_ph_step(node, (char)('0' + n / 10), PO_RESAMPLE_LEN);
    }
#pragma unroll
    for (int i = PO_RESAMPLE_LEN - 1; i >= 0; i--) node = po_ph_step(node, key[i], i);
    return po_voucher_from_state(hashedSeed, node);
}

// Finish a sibling hash state with character 0 (the empty seed has none).
__device__ __forceinline__ double po_hash_first(double state, const seed& sd, int d, int klen) {
    return sd.len > 0 ? po_ph_step(state, SEEDCHARS[d], klen) : state;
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

// Same seed walk as search_thread(). A work unit is handled in two passes: first the
// first draw of every seed, then the rerolls. In the second pass each lane works
// through its own list one draw at a time, so a seed needing many rerolls does not
// hold up the rest of the warp.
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

        u64 pending = 0;  // bit d: seed lo + d needs a reroll
        for (int d = 0; d < n; d++) {
            if (lo + d < first || lo + d >= end) continue;  // partial first/last unit
            const item v = po_voucher<'1'>(po_hash_first(hashed1, sd, d, 0),
                                       po_hash_first(node1, sd, d, PO_VOUCHER1_LEN));
            if (po_is_upgrade(v)) pending |= 1ULL << d;
            else if (v == Telescope) po_push(out, count, cap, (u64)(lo + d));
        }
        if (pending == 0) continue;

        // Names "_resample2".."_resample9" have one length, "_resample10" and up another.
        const double node18 = po_hash_siblings(sd, PO_RESAMPLE_LEN + 1);
        const double node19 = po_hash_siblings(sd, PO_RESAMPLE_LEN + 2);
        int resample = 2;
        while (pending != 0) {
            const int d = __ffsll((long long)pending) - 1;
            const int klen = PO_RESAMPLE_LEN + (resample < 10 ? 1 : 2);
            const item v = po_voucher_reroll<'1'>(po_hash_first(hashed1, sd, d, 0),
                                              po_hash_first(resample < 10 ? node18 : node19, sd, d, klen),
                                              resample);
            if (po_is_upgrade(v)) {
                resample++;
                continue;
            }
            if (v == Telescope) po_push(out, count, cap, (u64)(lo + d));
            pending &= pending - 1;  // done with seed d
            resample = 2;
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 2: after buying Telescope, Observatory is the ante 2 voucher.
//
// Telescope is owned and cannot come up again, Observatory is now on offer, and all
// other upgrades are still unavailable. A draw of anything unavailable is rerolled.
// The seeds here are not siblings, so each is hashed on its own.
// ---------------------------------------------------------------------------
constexpr int PO_CHUNK = 64;  // most seeds a thread handles per round

__device__ __forceinline__ bool po_unavailable_ante2(item v) {
    return v == Telescope || (po_is_upgrade(v) && v != Observatory);
}

// Hash state after every seed character, for a key of length klen.
__device__ __forceinline__ double po_hash_seed(const seed& sd, int klen) {
    return po_hash_first(po_hash_siblings(sd, klen), sd, sd.data[0], klen);
}

// Two passes over each round of seeds, as in the first kernel. What a reroll needs
// is kept from the first pass.
__global__ void po_kernel_observatory(const u64* in, u32 n, u64* out, u32* count, u32 cap) {
    const u32 stride = gridDim.x * blockDim.x;
    // Split each thread's seeds into equal rounds, so no short last round is left over.
    const u32 perThread = (n + stride - 1) / stride;
    const u32 rounds = (perThread + PO_CHUNK - 1) / PO_CHUNK;
    const int chunk = (int)((perThread + rounds - 1) / rounds);

    double hashed[PO_CHUNK], node18[PO_CHUNK];
    for (u32 base = blockIdx.x * blockDim.x + threadIdx.x; base < n; base += stride * chunk) {
        u64 pending = 0;  // bit k: seed k of this round needs a reroll
        for (int k = 0; k < chunk; k++) {
            const u32 i = base + k * stride;
            if (i >= n) break;
            const seed sd = seed_from_rank((i64)in[i]);
            const double h = po_hash_seed(sd, 0);
            const item v = po_voucher<'2'>(h, po_hash_seed(sd, PO_VOUCHER1_LEN));
            if (po_unavailable_ante2(v)) {
                pending |= 1ULL << k;
                hashed[k] = h;
                node18[k] = po_hash_seed(sd, PO_RESAMPLE_LEN + 1);
            } else if (v == Observatory) {
                po_push(out, count, cap, in[i]);
            }
        }

        int resample = 2;
        while (pending != 0) {
            const int k = __ffsll((long long)pending) - 1;
            const u32 i = base + k * stride;
            // "_resample10" and up is rare, so that hash state is redone when needed.
            const double node = resample < 10 ? node18[k]
                : po_hash_seed(seed_from_rank((i64)in[i]), PO_RESAMPLE_LEN + 2);
            const item v = po_voucher_reroll<'2'>(hashed[k], node, resample);
            if (po_unavailable_ante2(v)) {
                resample++;
                continue;
            }
            if (v == Observatory) po_push(out, count, cap, in[i]);
            pending &= pending - 1;
            resample = 2;
        }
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

// Seconds since `since`, which is then reset to now. Each call follows a blocking
// runtime call, so the interval covers the kernel that was just launched.
static double po_lap(std::chrono::steady_clock::time_point* since) {
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - *since).count();
    *since = now;
    return seconds;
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

    // Stage 1 keeps about 1 in 16 seeds and stage 2 about 1 in 16 of those.
    // The buffers leave a wide margin on top.
    const u32 cap1 = (u32)(batch / 8) + 4096;
    const u32 cap2 = cap1 / 8 + 4096;

    u64 *d_list1 = NULL, *d_list2 = NULL;
    u32 *d_count1 = NULL, *d_count2 = NULL;
    CUDA_CHECK(cudaMalloc(&d_list1, (size_t)cap1 * sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&d_list2, (size_t)cap2 * sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&d_count1, sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_count2, sizeof(u32)));
    CUDA_CHECK(cudaMemset(d_count1, 0, sizeof(u32)));
    CUDA_CHECK(cudaMemset(d_count2, 0, sizeof(u32)));

    i64 total1 = 0, total2 = 0;
    double time1 = 0, time2 = 0, time3 = 0;
    auto mark = std::chrono::steady_clock::now();
    for (i64 lo = first; lo < end;) {
        // End on a work unit boundary so no unit is split between batches.
        i64 hi = 1 + seed_unit(lo + batch - 1) * NUM_CHARS;
        if (hi > end) hi = end;

        po_kernel_telescope<<<blocks, threads>>>(lo, hi, d_list1, d_count1, cap1);
        const u32 n1 = po_take_count(d_count1, cap1);
        time1 += po_lap(&mark);
        if (n1 > 0) {
            po_kernel_observatory<<<po_blocks(n1, blocks, threads), threads>>>(d_list1, n1, d_list2, d_count2, cap2);
            const u32 n2 = po_take_count(d_count2, cap2);
            time2 += po_lap(&mark);
            if (n2 > 0) {
                po_kernel_perkeo<<<po_blocks(n2, blocks, threads), threads>>>(d_list2, n2, cutoff);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());  // also flushes device printf
                time3 += po_lap(&mark);
            }
            total2 += n2;
        }
        total1 += n1;
        lo = hi;
    }

    printf("Stage survivors: %lld after Telescope, %lld after Observatory\n", total1, total2);
    printf("Stage times: %.3fs Telescope, %.3fs Observatory, %.3fs Perkeo\n", time1, time2, time3);

    CUDA_CHECK(cudaFree(d_list1));
    CUDA_CHECK(cudaFree(d_list2));
    CUDA_CHECK(cudaFree(d_count1));
    CUDA_CHECK(cudaFree(d_count2));
}
