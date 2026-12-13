// Port of seed.cl: seed representation and iteration.
#pragma once
#include "util.cuh"

__constant__ char SEEDCHARS[] = "123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
constexpr int NUM_CHARS = 35;

// Replacement for OpenCL's char8 (used to pass the starting seed to the kernel).
typedef struct Char8 {
    char s[8];
} char8;

__device__ inline int s_char_num(char c) {
    return c - (49 + (c > 57) * 7);
}

typedef struct Seed {
    int data[8];
    int len;
} seed;

__device__ inline seed s_new_empty() {
    seed out;
    for (int i = 0; i < 8; i++) out.data[i] = 0;
    out.len = 0;
    return out;
}

__device__ inline seed s_new_c8(char8 str_seed) {
    seed out = s_new_empty();
    for (int i = 0; i < 8; i++) {
        if (str_seed.s[i] == '\0') {
            out.len = i;
            return out;
        }
        out.data[i] = s_char_num(str_seed.s[i]);
    }
    out.len = 8;
    return out;
}

// Search order: rank 0 is the empty seed, then all seeds of length 1, then length 2, ...
// Within one length the FIRST character varies fastest, so ranks 1+35k .. 35+35k are
// "siblings" that differ only in data[0] and can share hashing work.
__device__ inline seed seed_from_rank(i64 rank) {
    seed out = s_new_empty();
    if (rank == 0) return out;
    i64 n = rank - 1;
    i64 count = NUM_CHARS;  // number of seeds of length out.len
    out.len = 1;
    while (n >= count) {
        n -= count;
        count *= NUM_CHARS;
        out.len++;
    }
    for (int j = 0; j < out.len; j++) {
        out.data[j] = (int)(n % NUM_CHARS);
        n /= NUM_CHARS;
    }
    return out;
}

__device__ inline char s_char_at(seed* s, int c) {
    return SEEDCHARS[s->data[c]];
}

__device__ inline text s_to_string(seed* s) {
    text str;
    for (int i = 0; i < s->len; i++) str.str[i] = s_char_at(s, i);
    set_text_length(&str, s->len);
    return str;
}

__device__ inline void s_print(seed* s) {
    text s_str = s_to_string(s);
    printf("%s", s_str.str);
}

__device__ inline void s_print_rank(seed* s, i64 rank) {
    text s_str = s_to_string(s);
    printf("%s (%lld)\n", s_str.str, rank);
}

__device__ inline void s_next(seed* s) {
    s->data[s->len - 1] = (s->data[s->len - 1] + 1) % NUM_CHARS;
    int carry = s->data[s->len - 1] == 0;
    for (int i = s->len - 2; (i >= 0 && carry); i--) {
        s->data[i] = (s->data[i] + carry) % NUM_CHARS;
        carry = carry & (s->data[i] == 0);
    }
    s->len += carry;
}

// Advance the seed by n positions.
__device__ inline void s_skip(seed* s, i64 n) {
    int carry = 0;
    int i = s->len - 1;
    int j = 0;
    int data[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    while (n > 0 || carry || j < s->len) {
        int sum = carry + (int)(n % NUM_CHARS);
        // Branchless equivalent of: if (i >= 0) sum += s->data[i]; else sum--;
        sum += s->data[i * (i >= 0)] * (i >= 0) + -1 * (i < 0);
        data[j] = sum % NUM_CHARS;
        carry = sum >= NUM_CHARS;
        n /= NUM_CHARS;
        i--;
        j++;
    }
    s->len += (j - s->len) * (s->len <= j);
    for (int x = 0; x < s->len; x++) {
        s->data[s->len - 1 - x] = data[x];
    }
}
