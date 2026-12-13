// Port of util.cl: text helpers, pseudohash, Lua-compatible RNG.
#pragma once
#include <cstdio>
#include <cstring>
#include <cmath>

// OpenCL `long` is always 64-bit; CUDA `long` is not (Windows), so use explicit types.
typedef long long i64;
typedef unsigned long long u64;
typedef unsigned int u32;

// ---------------------------------------------------------------------------
// Fixed-size string
// ---------------------------------------------------------------------------
// Longest string we ever build is an RNG node name plus the seed (about 50 chars).
// Keep this small: text values live on each thread's stack.
#ifndef TEXT_MAX
#define TEXT_MAX 96
#endif

typedef struct Text {
    char str[TEXT_MAX];
    int len;
} text;

__device__ inline text init_text(const char* str, int len) {
    text t;
    for (int i = 0; i < len; i++) t.str[i] = str[i];
    t.len = len;
    t.str[t.len] = '\0';
    return t;
}

__device__ inline void set_text_length(text* t, int len) {
    t->len = len;
    t->str[t->len] = '\0';
}

__device__ inline text text_concat(text a, text b) {
    text temp = a;
    for (int j = 0; j < b.len; j++) temp.str[a.len + j] = b.str[j];
    set_text_length(&temp, temp.len + b.len);
    return temp;
}

// In-place appends (no by-value copies of `text`). x must be >= 0.
__device__ inline void text_append_cstr(text* t, const char* s) {
    int n = t->len;
    while (*s) t->str[n++] = *s++;
    t->len = n;
    t->str[n] = '\0';
}

__device__ inline void text_append_int(text* t, int x) {
    char buf[12];
    int d = 0;
    do {
        buf[d++] = '0' + x % 10;
        x /= 10;
    } while (x > 0);
    int n = t->len;
    while (d > 0) t->str[n++] = buf[--d];
    t->len = n;
    t->str[n] = '\0';
}

__device__ inline double fract(double f) {
    return f - floor(f);
}

// ---------------------------------------------------------------------------
// Pseudohash
//
// The OpenCL version multiplies/divides by (1<<k) with k = 32 on a 32-bit int.
// OpenCL masks shift counts (32 & 31 == 0), so that factor is really 1, and the
// code reduces to the form below. (CUDA would give 0 for a 32-bit shift by 32,
// so we write the effective computation out directly.)
// Build with --fmad=false so a*b+c is not fused; the result must match Lua's
// separately-rounded double arithmetic.
// ---------------------------------------------------------------------------
// One iteration of the hash. `i` is the character's index in the full string.
__device__ inline double ph_step(double num, char ch, int i) {
    double a = 1.1239285023 / num * ch * 3.141592653589793116;
    double b = 3.141592653589793116 * (i + 1);
    i64 int_part = (i64)(a + b);
    double fract_part = fract(fract(a) + fract(b));
    return fract((double)int_part + fract_part);
}

__device__ inline double pseudohash(const text& s) {
    double num = 1;
    for (int i = s.len - 1; i >= 0; i--) num = ph_step(num, s.str[i], i);
    return num;
}

__device__ inline double roundDigits(double f, int d) {
    double power = 1;
    for (int i = 0; i < d; i++) power *= 10;  // exact for d <= 22
    return round(f * power) / power;
}

// ---------------------------------------------------------------------------
// math.random (xoroshiro-like generator used by LuaJIT)
// ---------------------------------------------------------------------------
typedef union DoubleLong {
    double d;
    u64 ul;
} dbllong;

typedef struct LuaRandom {
    u64 state[4];
    dbllong out;
} lrandom;

__device__ inline void lr_next(lrandom* lr) {
    u64 z, r = 0;
    z = lr->state[0];
    z = (((z << 31) ^ z) >> 45) ^ ((z & (~0ULL << 1)) << 18);
    r ^= z;
    lr->state[0] = z;
    z = lr->state[1];
    z = (((z << 19) ^ z) >> 30) ^ ((z & (~0ULL << 6)) << 28);
    r ^= z;
    lr->state[1] = z;
    z = lr->state[2];
    z = (((z << 24) ^ z) >> 48) ^ ((z & (~0ULL << 9)) << 7);
    r ^= z;
    lr->state[2] = z;
    z = lr->state[3];
    z = (((z << 21) ^ z) >> 39) ^ ((z & (~0ULL << 17)) << 8);
    r ^= z;
    lr->state[3] = z;
    lr->out.ul = r;
}

__device__ inline void randdblmem(lrandom* lr) {
    lr_next(lr);
    lr->out.ul = (lr->out.ul & 4503599627370495ULL) | 4607182418800017408ULL;
}

__device__ inline lrandom randomseed(double d) {
    lrandom lr;
    u32 r = 0x11090601;
    for (int i = 0; i < 4; i++) {
        u64 u;
        u32 m = 1u << (r & 255);
        r >>= 8;
        // Two separate statements on purpose (no fused multiply-add).
        d = d * 3.14159265358979323846;
        d = d + 2.7182818284590452354;
        lr.out.d = d;
        u = lr.out.ul;
        if (u < m) u += m;
        lr.state[i] = u;
    }
    lr.out.ul = 0;
    for (int i = 0; i < 10; i++) lr_next(&lr);
    return lr;
}

__device__ inline double l_random(lrandom* lr) {
    randdblmem(lr);
    lr->out.d -= 1.0;
    return lr->out.d;
}

__device__ inline u64 l_randint(lrandom* lr, u64 min, u64 max) {
    l_random(lr);
    return (u64)(lr->out.d * (double)(max - min + 1)) + min;
}

// ---------------------------------------------------------------------------
// Misc
// ---------------------------------------------------------------------------
__device__ inline text int_to_str(int x) {
    int temp = x;
    int digits = 1;
    while (temp / 10 > 0) {
        digits++;
        temp /= 10;
    }
    text out;
    for (int i = digits - 1; i >= 0; i--) {
        out.str[i] = '0' + x % 10;
        x /= 10;
    }
    out.len = digits;
    out.str[digits] = '\0';
    return out;
}
