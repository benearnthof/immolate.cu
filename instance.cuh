// Port of instance.cl: the game instance, RNG access and item locks.
#pragma once
#include "util.cuh"
#include "seed.cuh"
#include "items.cuh"
#include "cache.cuh"

// One lock flag per item, stored as bits. Used like a bool array:
//     inst->locked[x] = true;   if (inst->locked[x]) ...
typedef struct LockSet {
    u32 bits[(ITEMS_END + 31) / 32];

    struct Ref {
        u32* word;
        u32 mask;
        __device__ operator bool() const { return (*word & mask) != 0; }
        __device__ Ref& operator=(bool v) {
            if (v) *word |= mask;
            else   *word &= ~mask;
            return *this;
        }
        // Without this, locked[a] = locked[b] would copy the proxy, not the flag.
        __device__ Ref& operator=(const Ref& o) { return *this = static_cast<bool>(o); }
    };

    __device__ Ref operator[](int i) { return Ref{&bits[i >> 5], 1u << (i & 31)}; }
    __device__ bool operator[](int i) const { return (bits[i >> 5] >> (i & 31)) & 1u; }
} lock_set;

typedef struct InstanceParameters {
    item deck;
    item stake;
    bool vouchers[32];
    bool showman;

    item deckCards[52];
    int deckSize;
    int handSize;
} instance_params;

// ---------------------------------------------------------------------------
// Shared pseudohash state
//
// pseudohash(key + seed) walks the string backwards, so it consumes seed characters
// len-1 .. 1 first. That partial result depends only on those characters and on the
// key's length, so sibling seeds (differing in character 0 only) can reuse it.
// The owner must set valid = 0 whenever any character other than 0, or the seed
// length, changes.
// ---------------------------------------------------------------------------
#ifndef PH_KEYLENS
#define PH_KEYLENS 48  // longer keys still work, they are just not cached
#endif

typedef struct PhShared {
    u64 valid;  // bit k set: state[k] is filled
    double state[PH_KEYLENS];
} ph_shared;

typedef struct GameInstance {
    seed sd;
    cache rngCache;
    double hashedSeed;
    lrandom rng;
    lock_set locked;
    instance_params params;
    ph_shared* ph;  // may be null: hash without sharing
} instance;

// Hash state after all seed characters, for a key of length klen placed before the seed.
__device__ inline double seed_hash_state(instance* inst, int klen) {
    const seed& s = inst->sd;
    ph_shared* ph = inst->ph;
    const bool cacheable = ph != nullptr && klen < PH_KEYLENS;
    double num = 1;
    if (cacheable && ((ph->valid >> klen) & 1)) {
        num = ph->state[klen];
    } else {
        for (int j = s.len - 1; j >= 1; j--) num = ph_step(num, SEEDCHARS[s.data[j]], klen + j);
        if (cacheable) {
            ph->state[klen] = num;
            ph->valid |= 1ULL << klen;
        }
    }
    if (s.len > 0) num = ph_step(num, SEEDCHARS[s.data[0]], klen);
    return num;
}

// pseudohash(key + seed), bit for bit.
__device__ inline double pseudohash_with_seed(instance* inst, const text& key) {
    double num = seed_hash_state(inst, key.len);
    for (int i = key.len - 1; i >= 0; i--) num = ph_step(num, key.str[i], i);
    return num;
}

// Initialize an instance in place, writing only what is read before it is written:
//   - RNG cache nodes: unused while nextFreeNode == 0.
//   - rng: every draw goes through a NodePath, which reseeds it first.
//   - deckCards: only element 0 matters; RETRY there makes init_deck() fill the deck.
__device__ inline void i_init(instance* inst, seed s, ph_shared* ph = nullptr) {
    memset(&inst->locked, 0, sizeof(inst->locked));  // everything unlocked
    inst->locked[RETRY] = true;                      // RETRY is always "locked"
    // An upgraded voucher is only offered once its base is owned; activate_voucher()
    // unlocks it. Base and upgrade alternate in the item list.
    for (int v = V_BEGIN + 2; v < V_END; v += 2) inst->locked[v] = true;
    memset(inst->params.vouchers, 0, sizeof(inst->params.vouchers));
    inst->params.deckCards[0] = RETRY;
    inst->sd = s;
    inst->ph = ph;
    inst->hashedSeed = seed_hash_state(inst, 0);  // pseudohash(seed)
    inst->rngCache.generatedFirstPack = false;
    inst->rngCache.nextFreeNode = 0;
    inst->params.deck = Red_Deck;
    inst->params.stake = White_Stake;
    inst->params.showman = false;
    inst->params.deckSize = 52;
    inst->params.handSize = 8;
}

// Convenience wrapper; prefer i_init to avoid copying the whole struct.
__device__ inline instance i_new(seed s) {
    instance inst;
    i_init(&inst, s);
    return inst;
}

// Looks up (or creates) the cache node for `p`, advances its state, and
// returns the value used to seed the Lua RNG.
__device__ inline double get_node_child(instance* inst, const NodePath& p) {
    cache* c = &inst->rngCache;
    const u64 key = node_key(p);
    int node_id = -1;

    for (int i = 0; i < c->nextFreeNode; i++) {
        if (c->nodes[i].key == key) {
            node_id = i;
            break;
        }
    }

    if (node_id == -1) {
        node_id = init_node(c, key);
        // The RNG stream is named by the node strings followed by the seed.
        text phvalue;
        phvalue.len = 0;
        phvalue.str[0] = '\0';
        for (int i = 0; i < p.depth; i++) append_node_str(&phvalue, p.types[i], p.ids[i]);
        c->nodes[node_id].rngState = pseudohash_with_seed(inst, phvalue);
    }

    c->nodes[node_id].rngState =
        roundDigits(fract(c->nodes[node_id].rngState * 1.72431234 + 2.134453429141), 13);
    return (c->nodes[node_id].rngState + inst->hashedSeed) / 2;
}

// (named inst_random/inst_randint to avoid clashing with libc random())
__device__ inline double inst_random(instance* inst, const NodePath& p) {
    if (p.depth > 0) inst->rng = randomseed(get_node_child(inst, p));
    return l_random(&inst->rng);
}

__device__ inline double inst_random_simple(instance* inst, rtype rt) {
    return inst_random(inst, NP(N_Type, rt));
}

__device__ inline u64 inst_randint(instance* inst, const NodePath& p, u64 min, u64 max) {
    if (p.depth > 0) inst->rng = randomseed(get_node_child(inst, p));
    return l_randint(&inst->rng, min, max);
}

// `items` is a list whose element 0 is its length (constant or local memory).
__device__ inline item randchoice(instance* inst, const NodePath& p, const item* items) {
    if (p.depth > 0) inst->rng = randomseed(get_node_child(inst, p));
    return items[l_randint(&inst->rng, 1, items[0])];
}

// The most common form of randchoice, with rerolls for locked items.
__device__ inline item randchoice_common(instance* inst, rtype rngType, rsrc src, int ante, const item* items) {
    item i = randchoice(inst, NP(N_Type, rngType, N_Source, src, N_Ante, ante), items);
    if (!inst->params.showman && inst->locked[i]) {
        int resampleNum = 1;
        while (inst->locked[i]) {
            i = randchoice(inst, NP(N_Type, rngType, N_Source, src, N_Ante, ante, N_Resample, resampleNum), items);
            resampleNum++;
        }
    }
    return i;
}

__device__ inline item randchoice_resample(instance* inst, rtype rngType, rsrc src, int ante, const item* items, int resampleNum) {
    return randchoice(inst, NP(N_Type, rngType, N_Source, src, N_Ante, ante, N_Resample, resampleNum), items);
}

__device__ inline item randchoice_simple(instance* inst, rtype rngType, const item* items) {
    return randchoice(inst, NP(N_Type, rngType), items);
}

// Same as randchoice_simple; kept for name parity (generic pointers handle local arrays).
__device__ inline item randchoice_simple_dynamic(instance* inst, rtype rngType, const item* items) {
    return randchoice_simple(inst, rngType, items);
}

__device__ inline item randweightedchoice(instance* inst, const NodePath& p, const weighteditem* items) {
    double poll = inst_random(inst, p) * items[0].weight;
    int idx = 1;
    double weight = 0;
    while (weight < poll) {
        weight += items[idx].weight;
        idx++;
    }
    return items[idx - 1]._item;
}

// Locks - NOT UPDATED FOR 1.0 (as upstream)
__device__ inline void init_locks(instance* inst, int ante, bool fresh_profile, bool fresh_run) {
    // Locked behind antes
    if (ante < 2) {
        inst->locked[The_Mouth] = true;
        inst->locked[The_Fish] = true;
        inst->locked[The_Wall] = true;
        inst->locked[The_House] = true;
        inst->locked[The_Mark] = true;
        inst->locked[The_Wheel] = true;
        inst->locked[The_Arm] = true;
        inst->locked[The_Water] = true;
        inst->locked[The_Needle] = true;
        inst->locked[The_Flint] = true;
        inst->locked[Negative_Tag] = true;
        inst->locked[Standard_Tag] = true;
        inst->locked[Meteor_Tag] = true;
        inst->locked[Buffoon_Tag] = true;
        inst->locked[Handy_Tag] = true;
        inst->locked[Garbage_Tag] = true;
        inst->locked[Ethereal_Tag] = true;
        inst->locked[Top_up_Tag] = true;
        inst->locked[Orbital_Tag] = true;
    }
    if (ante < 3) {
        inst->locked[The_Tooth] = true;
        inst->locked[The_Eye] = true;
    }
    if (ante < 4) inst->locked[The_Plant] = true;
    if (ante < 5) inst->locked[The_Serpent] = true;
    if (ante < 6) inst->locked[The_Ox] = true;

    // Locked in a fresh profile
    if (fresh_profile) {
        // Tags
        inst->locked[Negative_Tag] = true;
        inst->locked[Foil_Tag] = true;
        inst->locked[Holographic_Tag] = true;
        inst->locked[Polychrome_Tag] = true;

        // Jokers
        inst->locked[Golden_Ticket] = true;
        inst->locked[Mr_Bones] = true;
        inst->locked[Acrobat] = true;
        inst->locked[Sock_and_Buskin] = true;
        inst->locked[Swashbuckler] = true;
        inst->locked[Troubadour] = true;
        inst->locked[Certificate] = true;
        inst->locked[Smeared_Joker] = true;
        inst->locked[Throwback] = true;
        inst->locked[Hanging_Chad] = true;
        inst->locked[Rough_Gem] = true;
        inst->locked[Bloodstone] = true;
        inst->locked[Arrowhead] = true;
        inst->locked[Onyx_Agate] = true;
        inst->locked[Glass_Joker] = true;
        inst->locked[Showman] = true;
        inst->locked[Flower_Pot] = true;
        inst->locked[Blueprint] = true;
        inst->locked[Wee_Joker] = true;
        inst->locked[Merry_Andy] = true;
        inst->locked[Oops_All_6s] = true;
        inst->locked[The_Idol] = true;
        inst->locked[Seeing_Double] = true;
        inst->locked[Matador] = true;
        inst->locked[Hit_the_Road] = true;
        inst->locked[The_Duo] = true;
        inst->locked[The_Trio] = true;
        inst->locked[The_Family] = true;
        inst->locked[The_Order] = true;
        inst->locked[The_Tribe] = true;
        inst->locked[Stuntman] = true;
        inst->locked[Invisible_Joker] = true;
        inst->locked[Brainstorm] = true;
        inst->locked[Satellite] = true;
        inst->locked[Shoot_the_Moon] = true;
        inst->locked[Drivers_License] = true;
        inst->locked[Cartomancer] = true;
        inst->locked[Astronomer] = true;
        inst->locked[Burnt_Joker] = true;
        inst->locked[Bootstraps] = true;

        // Vouchers
        inst->locked[Overstock_Plus] = true;
        inst->locked[Liquidation] = true;
        inst->locked[Glow_Up] = true;
        inst->locked[Reroll_Glut] = true;
        inst->locked[Omen_Globe] = true;
        inst->locked[Observatory] = true;
        inst->locked[Nacho_Tong] = true;
        inst->locked[Recyclomancy] = true;
        inst->locked[Tarot_Tycoon] = true;
        inst->locked[Planet_Tycoon] = true;
        inst->locked[Money_Tree] = true;
        inst->locked[Antimatter] = true;
        inst->locked[Illusion] = true;
        inst->locked[Petroglyph] = true;
        inst->locked[Retcon] = true;
        inst->locked[Palette] = true;
    }

    // Locked at the start of a run
    if (fresh_run) {
        // Require hand discoveries
        inst->locked[Planet_X] = true;
        inst->locked[Ceres] = true;
        inst->locked[Eris] = true;
        inst->locked[Five_of_a_Kind] = true;
        inst->locked[Flush_House] = true;
        inst->locked[Flush_Five] = true;

        // Require specific card enhancements
        inst->locked[Stone_Joker] = true;
        inst->locked[Steel_Joker] = true;
        inst->locked[Glass_Joker] = true;
        inst->locked[Golden_Ticket] = true;
        inst->locked[Lucky_Cat] = true;

        // Requires Gros Michel death
        inst->locked[Cavendish] = true;

        // Vouchers
        inst->locked[Overstock_Plus] = true;
        inst->locked[Liquidation] = true;
        inst->locked[Glow_Up] = true;
        inst->locked[Reroll_Glut] = true;
        inst->locked[Omen_Globe] = true;
        inst->locked[Observatory] = true;
        inst->locked[Nacho_Tong] = true;
        inst->locked[Recyclomancy] = true;
        inst->locked[Tarot_Tycoon] = true;
        inst->locked[Planet_Tycoon] = true;
        inst->locked[Money_Tree] = true;
        inst->locked[Antimatter] = true;
        inst->locked[Illusion] = true;
        inst->locked[Petroglyph] = true;
        inst->locked[Retcon] = true;
        inst->locked[Palette] = true;
    }
}

// Things that are unlocked when switching antes
__device__ inline void init_unlocks(instance* inst, int ante, bool fresh_profile) {
    if (ante == 2) {
        inst->locked[The_Mouth] = false;
        inst->locked[The_Fish] = false;
        inst->locked[The_Wall] = false;
        inst->locked[The_House] = false;
        inst->locked[The_Mark] = false;
        inst->locked[The_Wheel] = false;
        inst->locked[The_Arm] = false;
        inst->locked[The_Water] = false;
        inst->locked[The_Needle] = false;
        inst->locked[The_Flint] = false;
        if (!fresh_profile) inst->locked[Negative_Tag] = false;
        inst->locked[Standard_Tag] = false;
        inst->locked[Meteor_Tag] = false;
        inst->locked[Buffoon_Tag] = false;
        inst->locked[Handy_Tag] = false;
        inst->locked[Garbage_Tag] = false;
        inst->locked[Ethereal_Tag] = false;
        inst->locked[Top_up_Tag] = false;
        inst->locked[Orbital_Tag] = false;
    }
    if (ante == 3) {
        inst->locked[The_Tooth] = false;
        inst->locked[The_Eye] = false;
    }
    if (ante == 4) inst->locked[The_Plant] = false;
    if (ante == 5) inst->locked[The_Serpent] = false;
    if (ante == 6) inst->locked[The_Ox] = false;
}
