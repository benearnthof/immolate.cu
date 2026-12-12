// Speedrunning seeds for Set Seed Skips (port of speedrun.cl).
// The primary strategy is a single Bull carrying the run.
//
// Score: number of tag skips survived if the run fails, or the final cash if it reaches 16 skips.
//
// Build with -DFILTER_FILE='"speedrun.cuh"' (CMake: -DFILTER=speedrun).
// The "lean" variant (speedrun_lean.cuh / -DFILTER=speedrun_lean) only changes how the Bull is
// searched for in the shop; see next_shop_joker_only() below. Results are identical.
#pragma once
#include "functions.cuh"

#ifdef SPEEDRUN_LEAN_SHOP
// Joker-only shop roll. The filter only cares which joker is in the shop, so:
//   - non-joker items return early (they only advance tarot/planet/spectral streams,
//     which this filter never reads), and
//   - edition and sticker rolls are skipped (they only advance their own separate streams).
// Every RNG stream is keyed independently, so the joker identity is exactly the same as with
// next_shop_item().value, with two fewer node hashes per joker.
__device__ inline item next_shop_joker_only(instance* inst, int ante) {
    shop shopInstance = get_shop_instance(inst);
    double card_type = inst_random(inst, NP(N_Type, R_Card_Type, N_Ante, ante)) * get_total_rate(shopInstance);
    if (get_item_type(shopInstance, card_type) != ItemType_Joker) return RETRY;
    return next_joker(inst, S_Shop, ante);
}
#endif

__device__ inline i64 filter(instance* inst) {
    init_locks(inst, 1, false, true);

    // Check for Bull in the two ante 2 shop slots (both slots are always rolled).
    bool foundBull = false;
    for (int i = 0; i < 2; i++) {
#ifdef SPEEDRUN_LEAN_SHOP
        if (next_shop_joker_only(inst, 2) == Bull) foundBull = true;
#else
        if (next_shop_item(inst, 2).value == Bull) foundBull = true;
#endif
    }
    if (!foundBull) return 0;

    i64 cash = 4;
    i64 doubles = 0;
    i64 skips = 0;
    // Scores needed to one-shot each ante with a 5x1 high card and Bull - ante 1 ignored
    const i64 anteReqs[8] = {0, 54, 103, 152, 207, 280, 372, 445};
    while (skips < 16) {
        if (skips == 2) {
            init_unlocks(inst, 2, false);
            cash -= 6;  // Buying Bull
        }
        item tag = next_tag(inst, 1 + skips / 2);
        // Filter bad tags (time loss)
        // Enabling the small ones for now
        // if (tag == Investment_Tag) return skips;
        // if (tag == Boss_Tag && doubles > 0) return skips;
        if (tag == Standard_Tag) return skips;
        if (tag == Charm_Tag) return skips;
        if (tag == Meteor_Tag) return skips;
        if (tag == Buffoon_Tag) return skips;
        if (tag == Ethereal_Tag) return skips;
        // if (tag == Top_up_Tag) return skips;
        // if (tag == Orbital_Tag) return skips;

        // The good tags
        if (tag == Double_Tag) doubles++;  // This one can lose time, might want to return skips; if we get time loss
        else doubles = 0;
        if (tag == Speed_Tag) {
            for (int i = 0; i <= doubles; i++) {
                cash += 5 * (skips + 1);
            }
            doubles = 0;
        }
        if (tag == Economy_Tag) {
            for (int i = 0; i <= doubles; i++) {
                if (cash < 40) {
                    cash *= 2;
                } else {
                    cash += 40;
                }
            }
        }
        skips++;

        // End of ante stuff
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
