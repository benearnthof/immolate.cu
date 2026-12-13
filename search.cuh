// The per-thread search loop. A filter must be included before this file.
#pragma once
#include "functions.cuh"

// atomicMax for signed 64-bit values, built from atomicCAS.
__device__ inline void atomic_max_i64(i64* addr, i64 val) {
    u64* a = (u64*)addr;
    u64 old = *a, assumed;
    do {
        assumed = old;
        if ((i64)assumed >= val) break;
        old = atomicCAS(a, assumed, (u64)val);
    } while (old != assumed);
}

// A work unit is a run of sibling seeds: unit 0 is the empty seed, unit u >= 1 holds
// ranks 1+35(u-1) .. 35u.
__host__ __device__ inline i64 seed_unit(i64 rank) {
    return rank == 0 ? 0 : (rank - 1) / NUM_CHARS + 1;
}

// Searches ranks [first, end). Thread gid takes every stride-th unit.
__device__ inline void search_thread(i64 gid, i64 stride, i64 first, i64 end, i64* filter_cutoff) {
    if (end <= first) return;
    const i64 last = seed_unit(end - 1);
    ph_shared ph;
    for (i64 u = seed_unit(first) + gid; u <= last; u += stride) {
        const i64 lo = u == 0 ? 0 : 1 + (u - 1) * NUM_CHARS;
        const int count = u == 0 ? 1 : NUM_CHARS;
        seed sd = seed_from_rank(lo);
        ph.valid = 0;  // new characters 1.. : nothing carries over
        for (int d = 0; d < count; d++) {
            if (lo + d < first || lo + d >= end) continue;  // partial first/last unit
            if (sd.len > 0) sd.data[0] = d;
            instance inst;
            i_init(&inst, sd, &ph);
            i64 score = filter(&inst);
            i64 cutoff = *(volatile i64*)filter_cutoff;
            if (score >= cutoff) {
                text s_str = s_to_string(&sd);
                printf("%s (%lld)\n", s_str.str, score);
#ifndef FIXED_FILTER_CUTOFF
                if (score > cutoff) atomic_max_i64(filter_cutoff, score);
#endif
            }
        }
    }
}
