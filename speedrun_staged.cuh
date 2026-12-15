// The speedrun filter as three kernels with survivor compaction. Same results as
// speedrun.cuh.
//
//   stage 1: all seeds in a batch   -> ranks that have Bull among their first two
//                                      uncommon picks, and which of the two it is
//   stage 2: those ranks            -> ranks that do have Bull in the ante 2 shop
//   stage 3: those ranks            -> run the tag loop, print the good ones
//
// Only the seed rank is passed between stages (stage 1 adds one flag bit to it).
// Build with -DFILTER_FILE='"speedrun_staged.cuh"' (CMake: -DFILTER=speedrun_staged).
#pragma once
#include <chrono>
#include "cuda_check.cuh"
#include "speedrun_lean.cuh"  // filter(), which search.cuh refers to
#include "search.cuh"         // seed_unit(), atomic_max_i64()

#define HAS_STAGED_SEARCH

// Append to a survivor list. The counter keeps counting past `cap` so that the
// host can detect an overflow.
__device__ inline void sr_push(u64* out, u32* count, u32 cap, u64 rank) {
    const u32 slot = atomicAdd(count, 1u);
    if (slot < cap) out[slot] = rank;
}

// Set in a stage 1 survivor when Bull is the second uncommon pick and not the first.
// Ranks need 42 bits, so the top bit is free.
constexpr u64 SR_SECOND_ONLY = 1ULL << 63;

// ---------------------------------------------------------------------------
// Stage 1: can one of the two shop slots be Bull?
//
// Bull is an uncommon joker, and the n-th uncommon joker in the ante 2 shop is the
// n-th pick from the "Joker2sho2" stream. There are only two slots, so unless one of
// the first two picks is Bull, neither slot is. This needs one stream instead of
// three, and does the same work for every seed.
//
// A pick that lands on a locked joker is rerolled from "Joker2sho2_resample2", then
// "_resample3" and so on. Each of those is a stream of its own that advances every
// time it is used, so if both picks reach the same one, the second gets its second value.
// ---------------------------------------------------------------------------
constexpr int SR_MAIN_LEN = 10;      // strlen("Joker2sho2")
constexpr int SR_RESAMPLE_LEN = 19;  // strlen("Joker2sho2_resample"), before the number

// The uncommon jokers that init_locks() locks at the start of a fresh run.
__device__ __forceinline__ bool sr_locked(item j) {
    return j == Stone_Joker || j == Steel_Joker || j == Glass_Joker || j == Lucky_Cat;
}

// ph_step() with one change, as po_ph_step() in perkeo_observatory_staged.cuh: the integer
// part of a + b is taken with trunc() instead of a round trip through i64. The result is
// bit for bit the same (a + b is far inside the i64 range for any nonzero num; num == 0
// gives NaN either way).
__device__ __forceinline__ double sr_ph_step(double num, char ch, int i) {
    double a = 1.1239285023 / num * ch * 3.141592653589793116;
    double b = 3.141592653589793116 * (i + 1);
    double int_part = trunc(a + b);
    double fract_part = fract(fract(a) + fract(b));
    return fract(int_part + fract_part);
}

// Hash state after seed characters len-1 .. 1, for a key of length klen before the
// seed. Shared by sibling seeds, which differ only in character 0.
__device__ __forceinline__ double sr_hash_siblings(const seed& sd, int klen) {
    double num = 1;
    for (int j = sd.len - 1; j >= 1; j--) num = sr_ph_step(num, SEEDCHARS[sd.data[j]], klen + j);
    return num;
}

// Finish a sibling state with character 0 = d (the empty seed has none).
__device__ __forceinline__ double sr_hash_first(double state, const seed& sd, int d, int klen) {
    return sd.len > 0 ? sr_ph_step(state, SEEDCHARS[d], klen) : state;
}

// The joker draw without running the generator, as po_first_draw_of_32() does in
// perkeo_observatory_staged.cuh (copied, so that the perkeo kernels stay untouched).
//
// The pick is l_randint(1, 64), which is bits 46..51 of the 11th lr_next() output
// after seeding (10 warm-up calls, then the draw), plus 1. Each of the four state
// words evolves on its own using only shifts, ANDs and XORs, so every output bit is
// the parity of a fixed subset of the seeded state bits. Those subsets (masks) are
// worked out at compile time.

// 11 steps of one state word; the shift amounts are those of lr_next().
__host__ __device__ constexpr u64 sr_advance_word(u64 z, int word) {
    const int a = word == 0 ? 31 : word == 1 ? 19 : word == 2 ? 24 : 21;
    const int b = word == 0 ? 45 : word == 1 ? 30 : word == 2 ? 48 : 39;
    const int c = word == 0 ? 1 : word == 1 ? 6 : word == 2 ? 9 : 17;
    const int d = word == 0 ? 18 : word == 1 ? 28 : word == 2 ? 7 : 8;
    for (int step = 0; step < 11; step++) z = (((z << a) ^ z) >> b) ^ ((z & (~0ULL << c)) << d);
    return z;
}

// Which seeded bits of state word `word` feed output bit `bit`.
__host__ __device__ constexpr u64 sr_draw_mask(int word, int bit) {
    u64 mask = 0;
    for (int j = 0; j < 64; j++) mask |= ((sr_advance_word(1ULL << j, word) >> bit) & 1ULL) << j;
    return mask;
}

template <int BIT>
__device__ __forceinline__ u32 sr_draw_bit(const u64 state[4]) {
    constexpr u64 m0 = sr_draw_mask(0, BIT), m1 = sr_draw_mask(1, BIT);
    constexpr u64 m2 = sr_draw_mask(2, BIT), m3 = sr_draw_mask(3, BIT);
    const u64 x = (state[0] & m0) ^ (state[1] & m1) ^ (state[2] & m2) ^ (state[3] & m3);
    return __popcll(x) & 1u;
}

// Same as l_randint(randomseed(d), 1, 64) - 1.
__device__ __forceinline__ u32 sr_first_draw_of_64(double d) {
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
    return sr_draw_bit<46>(state) | (sr_draw_bit<47>(state) << 1) | (sr_draw_bit<48>(state) << 2) |
           (sr_draw_bit<49>(state) << 3) | (sr_draw_bit<50>(state) << 4) | (sr_draw_bit<51>(state) << 5);
}

// Advance a stream and take its pick, as randchoice() does through get_node_child().
__device__ __forceinline__ item sr_pick(double* stream, double hashedSeed) {
    *stream = roundDigits(fract(*stream * 1.72431234 + 2.134453429141), 13);
    // UNCOMMON_JOKERS[0] is the list length, 64.
    return UNCOMMON_JOKERS[sr_first_draw_of_64((*stream + hashedSeed) / 2) + 1];
}

// Starting state of the stream "Joker2sho2_resample<n>", n from 2 to 99. `state` is
// the hash state after all seed characters for that name's length.
__device__ __forceinline__ double sr_resample_stream(double state, int n) {
    const char key[] = "Joker2sho2_resample";
    if (n < 10) {
        state = sr_ph_step(state, (char)('0' + n), SR_RESAMPLE_LEN);
    } else {
        state = sr_ph_step(state, (char)('0' + n % 10), SR_RESAMPLE_LEN + 1);
        state = sr_ph_step(state, (char)('0' + n / 10), SR_RESAMPLE_LEN);
    }
#pragma unroll
    for (int i = SR_RESAMPLE_LEN - 1; i >= 0; i--) state = sr_ph_step(state, key[i], i);
    return state;
}

// Same seed walk as search_thread(). A work unit is handled in two passes: first the
// two picks of every seed, then the rerolls of the few seeds that need them.
__global__ void sr_kernel_prefilter(i64 first, i64 end, u64* out, u32* count, u32 cap) {
    const i64 gid = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    const i64 stride = (i64)gridDim.x * blockDim.x;
    const i64 last = seed_unit(end - 1);
    const char key[] = "Joker2sho2";
    for (i64 u = seed_unit(first) + gid; u <= last; u += stride) {
        const i64 lo = u == 0 ? 0 : 1 + (u - 1) * NUM_CHARS;
        const int n = u == 0 ? 1 : NUM_CHARS;
        const seed sd = seed_from_rank(lo);
        const double hashed1 = sr_hash_siblings(sd, 0);
        const double main1 = sr_hash_siblings(sd, SR_MAIN_LEN);

        // A seed is passed on once it is known whether its first pick is Bull, because
        // stage 2 needs that. Bit d: seed lo + d has a locked first / second pick still
        // to be rerolled. Bit d of bull2: its second pick is Bull, the first is locked.
        u64 locked1 = 0, locked2 = 0, bull2 = 0;
        for (int d = 0; d < n; d++) {
            if (lo + d < first || lo + d >= end) continue;  // partial first/last unit
            const double hashedSeed = sr_hash_first(hashed1, sd, d, 0);
            double stream = sr_hash_first(main1, sd, d, SR_MAIN_LEN);
#pragma unroll
            for (int i = SR_MAIN_LEN - 1; i >= 0; i--) stream = sr_ph_step(stream, key[i], i);
            const item a = sr_pick(&stream, hashedSeed);
            const item b = sr_pick(&stream, hashedSeed);
            if (a == Bull) {
                sr_push(out, count, cap, (u64)(lo + d));
                continue;
            }
            if (sr_locked(a)) {
                locked1 |= 1ULL << d;
                if (b == Bull) bull2 |= 1ULL << d;
            } else if (b == Bull) {
                sr_push(out, count, cap, (u64)(lo + d) | SR_SECOND_ONLY);
                continue;
            }
            if (sr_locked(b)) locked2 |= 1ULL << d;
        }
        if ((locked1 | locked2) == 0) continue;

        // Names "_resample2".."_resample9" have one length, "_resample10" and up another.
        const double short1 = sr_hash_siblings(sd, SR_RESAMPLE_LEN + 1);
        const double long1 = sr_hash_siblings(sd, SR_RESAMPLE_LEN + 2);
        u64 pending = locked1 | locked2;
        int level = 2;  // which resample stream is next for the current seed
        bool firstOpen = false, secondOpen = false, secondBull = false, fresh = true;
        while (pending != 0) {
            const int d = __ffsll((long long)pending) - 1;
            if (fresh) {
                firstOpen = (locked1 >> d) & 1;
                secondOpen = (locked2 >> d) & 1;
                secondBull = (bull2 >> d) & 1;
                fresh = false;
            }
            const int klen = SR_RESAMPLE_LEN + (level < 10 ? 1 : 2);
            const double hashedSeed = sr_hash_first(hashed1, sd, d, 0);
            double stream = sr_resample_stream(sr_hash_first(level < 10 ? short1 : long1, sd, d, klen), level);
            bool firstBull = false;
            // The first pick, if still unresolved, takes this stream's first value and
            // the second pick the one after.
            if (firstOpen) {
                const item a = sr_pick(&stream, hashedSeed);
                firstBull = a == Bull;
                firstOpen = sr_locked(a);
            }
            if (secondOpen) {
                const item b = sr_pick(&stream, hashedSeed);
                secondBull = b == Bull;
                secondOpen = sr_locked(b);
            }
            // Finished once the first pick is Bull, or is known not to be and the second
            // pick is settled too (Bull is never locked, so secondBull means settled).
            if (firstBull || (!firstOpen && (secondBull || !secondOpen))) {
                if (firstBull) sr_push(out, count, cap, (u64)(lo + d));
                else if (secondBull) sr_push(out, count, cap, (u64)(lo + d) | SR_SECOND_ONLY);
                pending &= pending - 1;  // done with seed d
                level = 2;
                fresh = true;
            } else {
                level++;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 2: is one of the uncommon picks from stage 1 really in the shop?
//
// A shop slot takes an uncommon pick if it rolls a joker ("cdt2") of uncommon rarity
// ("rarity2sho", only drawn for jokers). The picks are used in order, so a first-pick
// Bull needs one such slot and a second-pick Bull needs both. Edition and sticker rolls
// have streams of their own, which nothing here reads.
// ---------------------------------------------------------------------------

// Starting state of the stream `key` for any one seed.
template <int LEN>
__device__ __forceinline__ double sr_stream(const seed& sd, const char (&key)[LEN]) {
    constexpr int klen = LEN - 1;
    double state = sr_hash_first(sr_hash_siblings(sd, klen), sd, sd.data[0], klen);
#pragma unroll
    for (int i = klen - 1; i >= 0; i--) state = sr_ph_step(state, key[i], i);
    return state;
}

// Advance a stream and draw from it, as inst_random() does.
__device__ __forceinline__ double sr_random(double* stream, double hashedSeed) {
    *stream = roundDigits(fract(*stream * 1.72431234 + 2.134453429141), 13);
    lrandom rng = randomseed((*stream + hashedSeed) / 2);
    return l_random(&rng);
}

__global__ void sr_kernel_shop(const u64* in, u32 n, u64* out, u32* count, u32 cap) {
    const u32 stride = gridDim.x * blockDim.x;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const bool secondOnly = (in[i] & SR_SECOND_ONLY) != 0;
        const u64 rank = in[i] & ~SR_SECOND_ONLY;
        const seed sd = seed_from_rank((i64)rank);
        const double hashedSeed = sr_hash_first(sr_hash_siblings(sd, 0), sd, sd.data[0], 0);
        double cardType = sr_stream(sd, "cdt2");
        double rarityRoll = sr_stream(sd, "rarity2sho");

        int uncommon = 0;
#pragma unroll
        for (int slot = 0; slot < 2; slot++) {
            // Rates on a Red Deck without vouchers: jokers 20 of 28.
            if (sr_random(&cardType, hashedSeed) * 28.0 < 20.0) {
                const double r = sr_random(&rarityRoll, hashedSeed);
                if (r > 0.7 && r <= 0.95) uncommon++;
            }
        }
        if (uncommon >= (secondOnly ? 2 : 1)) sr_push(out, count, cap, rank);
    }
}

// ---------------------------------------------------------------------------
// Stage 3: the tag loop of filter() in speedrun.cuh. Keep the two in step. It is
// copied so that the unstaged kernels stay untouched.
// ---------------------------------------------------------------------------
__device__ inline i64 sr_tag_run(instance* inst) {
    i64 cash = 4;
    i64 doubles = 0;
    i64 skips = 0;
    const i64 anteReqs[8] = {0, 54, 103, 152, 207, 280, 372, 445};
    while (skips < 16) {
        if (skips == 2) {
            init_unlocks(inst, 2, false);
            cash -= 6;  // Buying Bull
        }
        item tag = next_tag(inst, 1 + skips / 2);
        if (tag == Standard_Tag) return skips;
        if (tag == Charm_Tag) return skips;
        if (tag == Meteor_Tag) return skips;
        if (tag == Buffoon_Tag) return skips;
        if (tag == Ethereal_Tag) return skips;

        if (tag == Double_Tag) doubles++;
        else doubles = 0;
        if (tag == Speed_Tag) {
            for (int i = 0; i <= doubles; i++) cash += 5 * (skips + 1);
            doubles = 0;
        }
        if (tag == Economy_Tag) {
            for (int i = 0; i <= doubles; i++) {
                if (cash < 40) cash *= 2;
                else cash += 40;
            }
        }
        skips++;

        if (skips % 2 == 0) {
            if (cash < anteReqs[skips / 2 - 1]) return skips;
            if (skips != 16) {
                cash += 12;
                if (skips > 2) cash++;
            }
        }
    }
    return cash;
}

__global__ void sr_kernel_tags(const u64* in, u32 n, i64* filter_cutoff) {
    const u32 stride = gridDim.x * blockDim.x;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        seed sd = seed_from_rank((i64)in[i]);
        instance inst;
        i_init(&inst, sd);
        init_locks(&inst, 1, false, true);
        const i64 score = sr_tag_run(&inst);
        const i64 cutoff = *(volatile i64*)filter_cutoff;
        if (score >= cutoff) {
            text s_str = s_to_string(&sd);
            printf("%s (%lld)\n", s_str.str, score);
#ifndef FIXED_FILTER_CUTOFF
            if (score > cutoff) atomic_max_i64(filter_cutoff, score);
#endif
        }
    }
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------
static int sr_blocks(u32 n, int maxBlocks, int threads) {
    const u32 needed = (n + threads - 1) / threads;
    return needed < (u32)maxBlocks ? (int)needed : maxBlocks;
}

// Read a survivor counter back, then reset it for the next batch.
static u32 sr_take_count(u32* d_count, u32 cap) {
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

// Seconds since `since`, which is then reset to now.
static double sr_lap(std::chrono::steady_clock::time_point* since) {
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - *since).count();
    *since = now;
    return seconds;
}

// Searches ranks [first, end). batch = 0 picks 16 work units per thread.
static void staged_search(int blocks, int threads, i64 first, i64 end, i64 batch, i64 cutoff) {
    if (cutoff < 1) {
        fprintf(stderr, "The staged search only reports seeds with Bull: -c must be at least 1.\n");
        exit(EXIT_FAILURE);
    }
    const i64 maxBatch = 1LL << 30;
    if (batch <= 0) batch = (i64)blocks * threads * NUM_CHARS * 16;
    if (batch > maxBatch) batch = maxBatch;

    // Stage 1 keeps about 1 in 30 seeds and stage 2 about 1 in 170 of the batch.
    // The buffers leave a wide margin on top.
    const u32 cap1 = (u32)(batch / 16) + 4096;
    const u32 cap2 = cap1 / 4 + 4096;

    u64 *d_list1 = NULL, *d_list2 = NULL;
    u32 *d_count1 = NULL, *d_count2 = NULL;
    i64* d_cutoff = NULL;
    CUDA_CHECK(cudaMalloc(&d_list1, (size_t)cap1 * sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&d_list2, (size_t)cap2 * sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&d_count1, sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_count2, sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_cutoff, sizeof(i64)));
    CUDA_CHECK(cudaMemset(d_count1, 0, sizeof(u32)));
    CUDA_CHECK(cudaMemset(d_count2, 0, sizeof(u32)));
    CUDA_CHECK(cudaMemcpy(d_cutoff, &cutoff, sizeof(i64), cudaMemcpyHostToDevice));

    i64 total1 = 0, total2 = 0;
    double time1 = 0, time2 = 0, time3 = 0;
    auto mark = std::chrono::steady_clock::now();
    for (i64 lo = first; lo < end;) {
        // End on a work unit boundary so no unit is split between batches.
        i64 hi = 1 + seed_unit(lo + batch - 1) * NUM_CHARS;
        if (hi > end) hi = end;

        sr_kernel_prefilter<<<blocks, threads>>>(lo, hi, d_list1, d_count1, cap1);
        const u32 n1 = sr_take_count(d_count1, cap1);
        time1 += sr_lap(&mark);
        if (n1 > 0) {
            sr_kernel_shop<<<sr_blocks(n1, blocks, threads), threads>>>(d_list1, n1, d_list2, d_count2, cap2);
            const u32 n2 = sr_take_count(d_count2, cap2);
            time2 += sr_lap(&mark);
            if (n2 > 0) {
                sr_kernel_tags<<<sr_blocks(n2, blocks, threads), threads>>>(d_list2, n2, d_cutoff);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());  // also flushes device printf
                time3 += sr_lap(&mark);
            }
            total2 += n2;
        }
        total1 += n1;
        lo = hi;
    }

    printf("Stage survivors: %lld after prefilter, %lld with Bull\n", total1, total2);
    printf("Stage times: %.3fs prefilter, %.3fs shop, %.3fs tags\n", time1, time2, time3);

    CUDA_CHECK(cudaFree(d_list1));
    CUDA_CHECK(cudaFree(d_list2));
    CUDA_CHECK(cudaFree(d_count1));
    CUDA_CHECK(cudaFree(d_count2));
    CUDA_CHECK(cudaFree(d_cutoff));
}
