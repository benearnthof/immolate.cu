// Port of cache.cl: RNG node cache and the strings that make up RNG node names.
#pragma once
#include "util.cuh"

typedef enum RandomType {
    R_Joker_Common,
    R_Joker_Uncommon,
    R_Joker_Rare,
    R_Joker_Legendary,
    R_Joker_Rarity,
    R_Joker_Edition,
    R_Misprint,
    R_Standard_Has_Enhancement,
    R_Enhancement,
    R_Card,
    R_Standard_Edition,
    R_Standard_Has_Seal,
    R_Standard_Seal,
    R_Shop_Pack,
    R_Tarot,
    R_Spectral,
    R_Tags,
    R_Shuffle_New_Round,
    R_Card_Type,
    R_Planet,
    R_Lucky_Mult,
    R_Lucky_Money,
    R_Sigil,
    R_Ouija,
    R_Wheel_of_Fortune,
    R_Gros_Michel,
    R_Cavendish,
    R_Voucher,
    R_Voucher_Tag,
    R_Orbital_Tag,
    R_Soul,
    R_Erratic,
    R_Eternal,
    R_Perishable,
    R_Eternal_Perishable,
    R_Eternal_Perishable_Pack,
    R_Rental,
    R_Rental_Pack,
    R_Boss,
    R_END
} rtype;

typedef enum RNGSource {
    S_Shop,
    S_Emperor,
    S_High_Priestess,
    S_Judgement,
    S_Wraith,
    S_Arcana,
    S_Celestial,
    S_Spectral,
    S_Standard,
    S_Buffoon,
    S_Vagabond,
    S_Superposition,
    S_Seance,
    S_Sixth_Sense,
    S_Top_Up,
    S_Rare_Tag,
    S_Uncommon_Tag,
    S_Blue_Seal,
    S_Purple_Seal,
    S_8_Ball,
    S_Soul,
    S_Riff_Raff,
    S_Cartomancer,
    S_Null,
    SOURCE_END
} rsrc;

typedef enum NodeType {
    N_Type,
    N_Source,
    N_Ante,
    N_Resample
} ntype;

// ---------------------------------------------------------------------------
// String values for each node. Everything is appended in place to a caller-owned
// `text`; the old by-value versions (one 260-byte temporary per switch case on the
// stack) are what blew up the kernel's stack frame.
// ---------------------------------------------------------------------------
__device__ inline void append_type_str(text* t, int x) {
    switch (x) {
        case R_Joker_Common: text_append_cstr(t, "Joker1"); break;
        case R_Joker_Uncommon: text_append_cstr(t, "Joker2"); break;
        case R_Joker_Rare: text_append_cstr(t, "Joker3"); break;
        case R_Joker_Legendary: text_append_cstr(t, "Joker4"); break;
        case R_Joker_Rarity: text_append_cstr(t, "rarity"); break;
        case R_Joker_Edition: text_append_cstr(t, "edi"); break;
        case R_Misprint: text_append_cstr(t, "misprint"); break;
        case R_Standard_Has_Enhancement: text_append_cstr(t, "stdset"); break;
        case R_Enhancement: text_append_cstr(t, "Enhanced"); break;
        case R_Card: text_append_cstr(t, "front"); break;
        case R_Standard_Edition: text_append_cstr(t, "standard_edition"); break;
        case R_Standard_Has_Seal: text_append_cstr(t, "stdseal"); break;
        case R_Standard_Seal: text_append_cstr(t, "stdsealtype"); break;
        case R_Shop_Pack: text_append_cstr(t, "shop_pack"); break;
        case R_Tarot: text_append_cstr(t, "Tarot"); break;
        case R_Spectral: text_append_cstr(t, "Spectral"); break;
        case R_Tags: text_append_cstr(t, "Tag"); break;
        case R_Shuffle_New_Round: text_append_cstr(t, "nr"); break;
        case R_Card_Type: text_append_cstr(t, "cdt"); break;
        case R_Planet: text_append_cstr(t, "Planet"); break;
        case R_Lucky_Mult: text_append_cstr(t, "lucky_mult"); break;
        case R_Lucky_Money: text_append_cstr(t, "lucky_money"); break;
        case R_Sigil: text_append_cstr(t, "sigil"); break;
        case R_Ouija: text_append_cstr(t, "ouija"); break;
        case R_Wheel_of_Fortune: text_append_cstr(t, "wheel_of_fortune"); break;
        case R_Gros_Michel: text_append_cstr(t, "gros_michel"); break;
        case R_Cavendish: text_append_cstr(t, "cavendish"); break;
        case R_Voucher: text_append_cstr(t, "Voucher"); break;
        case R_Voucher_Tag: text_append_cstr(t, "Voucher_fromtag"); break;
        case R_Orbital_Tag: text_append_cstr(t, "orbital"); break;
        case R_Soul: text_append_cstr(t, "soul_"); break;
        case R_Erratic: text_append_cstr(t, "erratic"); break;
        case R_Eternal: text_append_cstr(t, "stake_shop_joker_eternal"); break;
        case R_Perishable: text_append_cstr(t, "ssjp"); break;
        case R_Rental: text_append_cstr(t, "ssjr"); break;
        case R_Eternal_Perishable: text_append_cstr(t, "etperpoll"); break;
        case R_Rental_Pack: text_append_cstr(t, "packssjr"); break;
        case R_Eternal_Perishable_Pack: text_append_cstr(t, "packetper"); break;
        case R_Boss: text_append_cstr(t, "boss"); break;
        default: break;
    }
}

__device__ inline void append_source_str(text* t, int x) {
    switch (x) {
        case S_Shop: text_append_cstr(t, "sho"); break;
        case S_Emperor: text_append_cstr(t, "emp"); break;
        case S_High_Priestess: text_append_cstr(t, "pri"); break;
        case S_Judgement: text_append_cstr(t, "jud"); break;
        case S_Wraith: text_append_cstr(t, "wra"); break;
        case S_Arcana: text_append_cstr(t, "ar1"); break;
        case S_Celestial: text_append_cstr(t, "pl1"); break;
        case S_Spectral: text_append_cstr(t, "spe"); break;
        case S_Standard: text_append_cstr(t, "sta"); break;
        case S_Buffoon: text_append_cstr(t, "buf"); break;
        case S_Vagabond: text_append_cstr(t, "vag"); break;
        case S_Superposition: text_append_cstr(t, "sup"); break;
        case S_8_Ball: text_append_cstr(t, "8ba"); break;
        case S_Seance: text_append_cstr(t, "sea"); break;
        case S_Sixth_Sense: text_append_cstr(t, "sixth"); break;
        case S_Top_Up: text_append_cstr(t, "top"); break;
        case S_Rare_Tag: text_append_cstr(t, "rta"); break;
        case S_Uncommon_Tag: text_append_cstr(t, "uta"); break;
        case S_Blue_Seal: text_append_cstr(t, "blusl"); break;
        case S_Purple_Seal: text_append_cstr(t, "8ba"); break;
        case S_Soul: text_append_cstr(t, "sou"); break;
        case S_Riff_Raff: text_append_cstr(t, "rif"); break;
        case S_Cartomancer: text_append_cstr(t, "car"); break;
        default: break;
    }
}

__device__ inline void append_resample_str(text* t, int x) {
    if (x == 0) return;
    text_append_cstr(t, "_resample");
    text_append_int(t, x + 1);
}

__device__ inline void append_node_str(text* t, int nt, int x) {
    switch (nt) {
        case N_Type:     append_type_str(t, x); break;
        case N_Source:   append_source_str(t, x); break;
        case N_Ante:     text_append_int(t, x); break;
        case N_Resample: append_resample_str(t, x); break;
    }
}

// By-value wrappers kept for debugging / compatibility.
__device__ inline text type_str(int x)       { text t; t.len = 0; t.str[0] = '\0'; append_type_str(&t, x); return t; }
__device__ inline text source_str(int x)     { text t; t.len = 0; t.str[0] = '\0'; append_source_str(&t, x); return t; }
__device__ inline text resample_str(int x)   { text t; t.len = 0; t.str[0] = '\0'; append_resample_str(&t, x); return t; }
__device__ inline text node_str(ntype nt, int x) { text t; t.len = 0; t.str[0] = '\0'; append_node_str(&t, nt, x); return t; }

// ---------------------------------------------------------------------------
// A node "path": up to four (type, value) pairs identifying one RNG stream.
// Replaces the OpenCL compound literals ((__private ntype[]){...}), which are
// not valid C++. Build one with NP(N_Type, R_Tarot, N_Ante, ante).
// ---------------------------------------------------------------------------
typedef struct NodePath {
    unsigned char types[4];
    unsigned char ids[4];  // every id (type, source, ante, resample) is < 256
    int depth;
} NodePath;

__device__ inline NodePath NP(ntype t0, int i0) {
    NodePath p;
    p.depth = 1;
    p.types[0] = t0; p.ids[0] = i0;
    return p;
}
__device__ inline NodePath NP(ntype t0, int i0, ntype t1, int i1) {
    NodePath p = NP(t0, i0);
    p.depth = 2;
    p.types[1] = t1; p.ids[1] = i1;
    return p;
}
__device__ inline NodePath NP(ntype t0, int i0, ntype t1, int i1, ntype t2, int i2) {
    NodePath p = NP(t0, i0, t1, i1);
    p.depth = 3;
    p.types[2] = t2; p.ids[2] = i2;
    return p;
}
__device__ inline NodePath NP(ntype t0, int i0, ntype t1, int i1, ntype t2, int i2, ntype t3, int i3) {
    NodePath p = NP(t0, i0, t1, i1, t2, i2);
    p.depth = 4;
    p.types[3] = t3; p.ids[3] = i3;
    return p;
}

// ---------------------------------------------------------------------------
// Cache
// ---------------------------------------------------------------------------
// A node is identified by a single 64-bit key: depth (3 bits), then 10 bits per path
// element (2 bit node type + 8 bit id). Comparing keys replaces the old element-wise compare.
typedef struct RNGInfo {
    u64 key;
    double rngState;
} rnginfo;

__device__ inline u64 node_key(const NodePath& p) {
    u64 k = (u64)p.depth;
    for (int i = 0; i < p.depth; i++) {
        k |= ((u64)p.types[i] | ((u64)p.ids[i] << 2)) << (3 + 10 * i);
    }
    return k;
}

#ifndef CACHE_SIZE
#define CACHE_SIZE 64
#endif

typedef struct Cache {
    rnginfo nodes[CACHE_SIZE];
    bool generatedFirstPack;
    int nextFreeNode;
} cache;

__device__ inline int init_node(cache* c, u64 key) {
    c->nodes[c->nextFreeNode].key = key;
    c->nextFreeNode++;
    return c->nextFreeNode - 1;
}
