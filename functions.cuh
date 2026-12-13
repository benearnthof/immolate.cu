// Port of functions.cl: item generation helpers that filters use.
// Targets Balatro 1.0.1f. Older-version / demo branches were dropped.
#pragma once
#include "instance.cuh"

typedef struct Card {
    item base;
    item enhancement;
    item edition;
    item seal;
} card;

// ---------------------------------------------------------------------------
// Vouchers
// ---------------------------------------------------------------------------
__device__ inline bool is_voucher_active(instance* inst, item voucher) {
    return inst->params.vouchers[voucher - (V_BEGIN + 1)];
}

__device__ inline void activate_voucher(instance* inst, item voucher) {
    int voucherIndex = voucher - (V_BEGIN + 1);
    inst->params.vouchers[voucherIndex] = true;
    inst->locked[voucher] = true;

    // Upgraded version requires base voucher activated.
    if (voucherIndex % 2 == 1) {
        inst->params.vouchers[voucherIndex - 1] = true;
    } else {
        inst->locked[voucher + 1] = false;
    }
}

// ---------------------------------------------------------------------------
// Standard (playing) cards
// ---------------------------------------------------------------------------
__device__ inline item standard_enhancement(instance* inst, int ante) {
    if (inst_random(inst, NP(N_Type, R_Standard_Has_Enhancement, N_Ante, ante)) <= 0.6) return No_Enhancement;
    return randchoice_common(inst, R_Enhancement, S_Standard, ante, ENHANCEMENTS);
}

__device__ inline item standard_base(instance* inst, int ante) {
    return randchoice_common(inst, R_Card, S_Standard, ante, CARDS);
}

__device__ inline item standard_edition(instance* inst, int ante) {
    double val = inst_random(inst, NP(N_Type, R_Standard_Edition, N_Ante, ante));
    if (val > 0.988) return Polychrome;
    if (val > 0.96) return Holographic;
    if (val > 0.92) return Foil;
    return No_Edition;
}

__device__ inline item standard_seal(instance* inst, int ante) {
    if (inst_random(inst, NP(N_Type, R_Standard_Has_Seal, N_Ante, ante)) <= 0.8) return No_Seal;
    double val = inst_random(inst, NP(N_Type, R_Standard_Seal, N_Ante, ante));
    if (val > 0.75) return Red_Seal;
    if (val > 0.5) return Blue_Seal;
    if (val > 0.25) return Gold_Seal;
    return Purple_Seal;
}

__device__ inline card standard_card(instance* inst, int ante) {
    card out;
    out.enhancement = standard_enhancement(inst, ante);
    out.base = standard_base(inst, ante);
    out.edition = standard_edition(inst, ante);
    out.seal = standard_seal(inst, ante);
    return out;
}

// ---------------------------------------------------------------------------
// Packs
// ---------------------------------------------------------------------------
__device__ inline item next_pack(instance* inst, int ante) {
    // Actually happens on the first pack in the first shop you open, regardless of seed.
    // This will happen in one of the first two antes (ante 2 for fullskip runs).
    // To override this, manually change the generatedFirstPack variable.
    if (ante <= 2 && !inst->rngCache.generatedFirstPack) {
        inst->rngCache.generatedFirstPack = true;
        return Buffoon_Pack;
    }
    return randweightedchoice(inst, NP(N_Type, R_Shop_Pack, N_Ante, ante), PACKS);
}

// ---------------------------------------------------------------------------
// Consumables
// ---------------------------------------------------------------------------
__device__ inline item next_tarot(instance* inst, rsrc itemSource, int ante, bool soulable) {
    if (soulable && (inst->params.showman || !inst->locked[The_Soul]) &&
        inst_random(inst, NP(N_Type, R_Soul, N_Type, R_Tarot, N_Ante, ante)) > 0.997) {
        return The_Soul;
    }
    return randchoice_common(inst, R_Tarot, itemSource, ante, TAROTS);
}

__device__ inline item next_planet(instance* inst, rsrc itemSource, int ante, bool soulable) {
    if (soulable && (inst->params.showman || !inst->locked[Black_Hole]) &&
        inst_random(inst, NP(N_Type, R_Soul, N_Type, R_Planet, N_Ante, ante)) > 0.997) {
        return Black_Hole;
    }
    return randchoice_common(inst, R_Planet, itemSource, ante, PLANETS);
}

__device__ inline item next_spectral(instance* inst, rsrc itemSource, int ante, bool soulable) {
    if (soulable) {
        item forcedKey = RETRY;
        if ((inst->params.showman || !inst->locked[The_Soul]) &&
            inst_random(inst, NP(N_Type, R_Soul, N_Type, R_Spectral, N_Ante, ante)) > 0.997) {
            forcedKey = The_Soul;
        }
        if ((inst->params.showman || !inst->locked[Black_Hole]) &&
            inst_random(inst, NP(N_Type, R_Soul, N_Type, R_Spectral, N_Ante, ante)) > 0.997) {
            forcedKey = Black_Hole;
        }
        if (forcedKey != RETRY) return forcedKey;
    }
    return randchoice_common(inst, R_Spectral, itemSource, ante, SPECTRALS);
}

// ---------------------------------------------------------------------------
// Jokers
// ---------------------------------------------------------------------------
// Rarity of the next joker for the given source. Only consumes RNG for
// sources that actually roll for rarity.
__device__ inline rarity next_joker_rarity(instance* inst, rsrc itemSource, int ante) {
    if (itemSource == S_Soul) return Rarity_Legendary;
    if (itemSource == S_Wraith) return Rarity_Rare;
    if (itemSource == S_Rare_Tag) return Rarity_Rare;
    if (itemSource == S_Uncommon_Tag) return Rarity_Uncommon;
    if (itemSource == S_Riff_Raff) return Rarity_Common;

    double r = inst_random(inst, NP(N_Type, R_Joker_Rarity, N_Ante, ante, N_Source, itemSource));
    if (r > 0.95) return Rarity_Rare;
    if (r > 0.7) return Rarity_Uncommon;
    return Rarity_Common;
}

__device__ inline item next_joker_edition(instance* inst, rsrc itemSource, int ante) {
    double poll = inst_random(inst, NP(N_Type, R_Joker_Edition, N_Source, itemSource, N_Ante, ante));
    if (poll > 0.997) return Negative;
    if (poll > 0.994) return Polychrome;
    if (poll > 0.98) return Holographic;
    if (poll > 0.96) return Foil;
    return No_Edition;
}

// Roll the joker itself, given an already-rolled rarity.
__device__ inline item joker_of_rarity(instance* inst, rarity r, rsrc itemSource, int ante) {
    // Since 1.0.1 Legendaries come from one stream, "Joker4", whatever the source and ante.
    if (r == Rarity_Legendary) return randchoice_simple(inst, R_Joker_Legendary, LEGENDARY_JOKERS);
    if (r == Rarity_Rare)      return randchoice_common(inst, R_Joker_Rare, itemSource, ante, RARE_JOKERS);
    if (r == Rarity_Uncommon)  return randchoice_common(inst, R_Joker_Uncommon, itemSource, ante, UNCOMMON_JOKERS);
    return randchoice_common(inst, R_Joker_Common, itemSource, ante, COMMON_JOKERS);
}

// Joker + rarity + edition + stickers.
__device__ inline jokerdata next_joker_with_info(instance* inst, rsrc itemSource, int ante) {
    rarity nextRarity = next_joker_rarity(inst, itemSource, ante);
    item nextJoker = joker_of_rarity(inst, nextRarity, itemSource, ante);

    jokerstickers nextStickers = {false, false, false};
    if (itemSource == S_Shop || itemSource == S_Buffoon) {
        double stickerPoll = inst_random(inst, NP(N_Type,
            (itemSource == S_Buffoon) ? R_Eternal_Perishable_Pack : R_Eternal_Perishable, N_Ante, ante));
        if (inst->params.stake >= Black_Stake && stickerPoll > 0.7) {
            if (nextJoker != Gros_Michel && nextJoker != Ice_Cream && nextJoker != Cavendish && nextJoker != Luchador
             && nextJoker != Turtle_Bean && nextJoker != Diet_Cola && nextJoker != Popcorn   && nextJoker != Ramen
             && nextJoker != Seltzer     && nextJoker != Mr_Bones  && nextJoker != Invisible_Joker)
                nextStickers.eternal = true;
        }
        if (inst->params.stake >= Orange_Stake && stickerPoll > 0.4 && stickerPoll <= 0.7) {
            if (nextJoker != Ceremonial_Dagger && nextJoker != Ride_the_Bus   && nextJoker != Runner  && nextJoker != Constellation
             && nextJoker != Green_Joker       && nextJoker != Red_Card       && nextJoker != Madness && nextJoker != Square_Joker
             && nextJoker != Vampire           && nextJoker != Rocket         && nextJoker != Obelisk && nextJoker != Lucky_Cat
             && nextJoker != Flash_Card        && nextJoker != Spare_Trousers && nextJoker != Castle  && nextJoker != Wee_Joker)
                nextStickers.perishable = true;
        }
        if (inst->params.stake >= Gold_Stake) {
            nextStickers.rental = inst_random(inst, NP(N_Type,
                (itemSource == S_Buffoon) ? R_Rental_Pack : R_Rental, N_Ante, ante)) > 0.7;
        }
    }

    jokerdata out;
    out.joker = nextJoker;
    out._rarity = nextRarity;
    out.edition = next_joker_edition(inst, itemSource, ante);
    out.stickers = nextStickers;
    return out;
}

// Does the minimum RNG work needed to get just the joker.
__device__ inline item next_joker(instance* inst, rsrc itemSource, int ante) {
    rarity r = next_joker_rarity(inst, itemSource, ante);
    return joker_of_rarity(inst, r, itemSource, ante);
}

// ---------------------------------------------------------------------------
// Shop
// ---------------------------------------------------------------------------
__device__ inline shop get_shop_instance(instance* inst) {
    shop s;
    s.jokerRate = 20;
    s.tarotRate = 4;
    s.planetRate = 4;
    s.playingCardRate = 0;
    s.spectralRate = 0;

    if (inst->params.deck == Ghost_Deck) s.spectralRate = 2;

    if (is_voucher_active(inst, Tarot_Tycoon)) s.tarotRate = 32;
    else if (is_voucher_active(inst, Tarot_Merchant)) s.tarotRate = 9.6;

    if (is_voucher_active(inst, Planet_Tycoon)) s.planetRate = 32;
    else if (is_voucher_active(inst, Planet_Merchant)) s.planetRate = 9.6;

    if (is_voucher_active(inst, Magic_Trick)) s.playingCardRate = 4;
    return s;
}

__device__ inline double get_total_rate(shop s) {
    return s.jokerRate + s.tarotRate + s.planetRate + s.playingCardRate + s.spectralRate;
}

__device__ inline itemtype get_item_type(shop s, double v) {
    // Jokers -> Tarots -> Planets -> Playing Cards -> Spectrals
    if (v < s.jokerRate) return ItemType_Joker;
    v -= s.jokerRate;
    if (v < s.tarotRate) return ItemType_Tarot;
    v -= s.tarotRate;
    if (v < s.planetRate) return ItemType_Planet;
    v -= s.planetRate;
    if (v < s.playingCardRate) return ItemType_PlayingCard;
    return ItemType_Spectral;
}

__device__ inline shopitem next_shop_item(instance* inst, int ante) {
    shop shopInstance = get_shop_instance(inst);
    double card_type = inst_random(inst, NP(N_Type, R_Card_Type, N_Ante, ante)) * get_total_rate(shopInstance);
    itemtype type = get_item_type(shopInstance, card_type);

    item shopItem = RETRY;
    jokerdata shopJoker;
    memset(&shopJoker, 0, sizeof(shopJoker));
    if (type == ItemType_Joker) {
        shopJoker = next_joker_with_info(inst, S_Shop, ante);
        shopItem = shopJoker.joker;
    } else if (type == ItemType_Tarot) {
        shopItem = next_tarot(inst, S_Shop, ante, false);
    } else if (type == ItemType_Planet) {
        shopItem = next_planet(inst, S_Shop, ante, false);
    } else if (type == ItemType_Spectral) {
        shopItem = next_spectral(inst, S_Shop, ante, false);
    } else if (type == ItemType_PlayingCard) {
        // TODO: playing card support (as upstream).
        shopItem = RETRY;
    }

    shopitem out;
    out.type = type;
    out.value = shopItem;
    out.joker = shopJoker;
    return out;
}

// Deprecated upstream; use next_shop_item().
__device__ inline item shop_joker(instance* inst, int ante) {
    double card_type = inst_random(inst, NP(N_Type, R_Card_Type, N_Ante, ante)) * 28;
    if (card_type <= 20) return next_joker(inst, S_Shop, ante);
    return RETRY;
}
__device__ inline item shop_tarot(instance* inst, int ante) {
    double card_type = inst_random(inst, NP(N_Type, R_Card_Type, N_Ante, ante)) * 28;
    if (card_type > 20 && card_type <= 24) return next_tarot(inst, S_Shop, ante, false);
    return RETRY;
}
__device__ inline item shop_planet(instance* inst, int ante) {
    double card_type = inst_random(inst, NP(N_Type, R_Card_Type, N_Ante, ante)) * 28;
    if (card_type > 24) return next_planet(inst, S_Shop, ante, false);
    return RETRY;
}

__device__ inline item next_tag(instance* inst, int ante) {
    return randchoice_common(inst, R_Tags, S_Null, ante, TAGS);
}

// ---------------------------------------------------------------------------
// Pack contents
// ---------------------------------------------------------------------------
__device__ inline void arcana_pack(item out[], int size, instance* inst, int ante) {
    for (int i = 0; i < size; i++) {
        out[i] = next_tarot(inst, S_Arcana, ante, true);
        if (!inst->params.showman) inst->locked[out[i]] = true;  // temporary, so items don't repeat
    }
    for (int i = 0; i < size; i++) inst->locked[out[i]] = false;
}
__device__ inline void celestial_pack(item out[], int size, instance* inst, int ante) {
    for (int i = 0; i < size; i++) {
        out[i] = next_planet(inst, S_Celestial, ante, true);
        if (!inst->params.showman) inst->locked[out[i]] = true;
    }
    for (int i = 0; i < size; i++) inst->locked[out[i]] = false;
}
__device__ inline void spectral_pack(item out[], int size, instance* inst, int ante) {
    for (int i = 0; i < size; i++) {
        out[i] = next_spectral(inst, S_Spectral, ante, true);
        if (!inst->params.showman) inst->locked[out[i]] = true;
    }
    for (int i = 0; i < size; i++) inst->locked[out[i]] = false;
}
__device__ inline void buffoon_pack(item out[], int size, instance* inst, int ante) {
    for (int i = 0; i < size; i++) {
        out[i] = next_joker(inst, S_Buffoon, ante);
        if (!inst->params.showman) inst->locked[out[i]] = true;
    }
    for (int i = 0; i < size; i++) inst->locked[out[i]] = false;
}
__device__ inline void buffoon_pack_detailed(jokerdata out[], int size, instance* inst, int ante) {
    for (int i = 0; i < size; i++) {
        out[i] = next_joker_with_info(inst, S_Buffoon, ante);
        if (!inst->params.showman) inst->locked[out[i].joker] = true;
    }
    for (int i = 0; i < size; i++) inst->locked[out[i].joker] = false;
}
__device__ inline void buffoon_pack_editions(item out[], int size, instance* inst, int ante) {
    for (int i = 0; i < size; i++) out[i] = next_joker_edition(inst, S_Buffoon, ante);
}
__device__ inline void standard_pack(card out[], int size, instance* inst, int ante) {
    for (int i = 0; i < size; i++) out[i] = standard_card(inst, ante);
}

// ---------------------------------------------------------------------------
// More specific RNG types
// ---------------------------------------------------------------------------
__device__ inline int misprint(instance* inst) {
    return (int)inst_randint(inst, NP(N_Type, R_Misprint), 0, 23);
}
__device__ inline bool lucky_mult(instance* inst) {
    return inst_random_simple(inst, R_Lucky_Mult) < 1.0 / 5;
}
__device__ inline bool lucky_money(instance* inst) {
    return inst_random_simple(inst, R_Lucky_Money) < 1.0 / 15;
}
__device__ inline item sigil_suit(instance* inst) {
    return randchoice_simple(inst, R_Sigil, SUITS);
}
__device__ inline item ouija_rank(instance* inst) {
    return randchoice_simple(inst, R_Ouija, RANKS);
}
__device__ inline item wheel_of_fortune_edition(instance* inst) {
    if (inst_random_simple(inst, R_Wheel_of_Fortune) < 1.0 / 4) {
        inst_random_simple(inst, R_Wheel_of_Fortune);  // burn function call
        double poll = inst_random_simple(inst, R_Wheel_of_Fortune);
        if (poll > 0.85) return Polychrome;
        if (poll > 0.5) return Holographic;
        return Foil;
    }
    return No_Edition;
}
__device__ inline bool gros_michel_extinct(instance* inst) {
    return inst_random_simple(inst, R_Gros_Michel) < 1.0 / 6;  // lowered in 1.0.1
}
__device__ inline bool cavendish_extinct(instance* inst) {
    return inst_random_simple(inst, R_Cavendish) < 1.0 / 1000;
}

// ---------------------------------------------------------------------------
// Vouchers
// ---------------------------------------------------------------------------
__device__ inline item next_voucher(instance* inst, int ante) {
    item i = randchoice(inst, NP(N_Type, R_Voucher, N_Ante, ante), VOUCHERS);
    int resampleNum = 1;
    while (inst->locked[i]) {
        i = randchoice(inst, NP(N_Type, R_Voucher, N_Ante, ante, N_Resample, resampleNum), VOUCHERS);
        resampleNum++;
    }
    return i;
}

__device__ inline item next_voucher_from_tag(instance* inst, int ante) {
    item i = randchoice_simple(inst, R_Voucher_Tag, VOUCHERS);
    int resampleNum = 1;
    while (inst->locked[i]) {
        i = randchoice(inst, NP(N_Type, R_Voucher_Tag, N_Resample, resampleNum), VOUCHERS);
        resampleNum++;
    }
    return i;
}

// ---------------------------------------------------------------------------
// Bosses
// ---------------------------------------------------------------------------
__device__ inline int collect_bosses(instance* inst, int ante, item pool[]) {
    int n = 0;
    for (int i = 1; i <= BOSSES[0]; i++) {
        item b = BOSSES[i];
        if (inst->locked[b]) continue;
        if ((ante % 8 == 0 && b > B_F_BEGIN) || (ante % 8 != 0 && b < B_F_BEGIN)) pool[n++] = b;
    }
    return n;
}

__device__ inline item next_boss(instance* inst, int ante) {
    item boss_pool[28];  // BOSSES[0]
    int n = collect_bosses(inst, ante, boss_pool);
    if (n == 0) {  // all bosses used up, reopen the pool
        if (ante % 8 == 0) {
            for (int i = B_F_BEGIN + 1; i < B_F_END; i++) inst->locked[i] = false;
        } else {
            for (int i = B_BEGIN + 1; i < B_F_BEGIN; i++) inst->locked[i] = false;
        }
        n = collect_bosses(inst, ante, boss_pool);
    }
    inst->rng = randomseed(get_node_child(inst, NP(N_Type, R_Boss)));
    item chosen = boss_pool[l_randint(&inst->rng, 0, n - 1)];
    inst->locked[chosen] = true;
    return chosen;
}

// ---------------------------------------------------------------------------
// Decks
// ---------------------------------------------------------------------------
// Bubble sort, feel free to swap in something faster.
__device__ inline void sort_deck(item array[], int arrayLength) {
    for (int i = 0; i < arrayLength - 1; i++) {
        for (int j = 0; j < arrayLength - i - 1; j++) {
            if (array[j] > array[j + 1]) {
                item tmp = array[j];
                array[j] = array[j + 1];
                array[j + 1] = tmp;
            }
        }
    }
}

__device__ inline void init_erratic_deck(instance* inst) {
    for (int i = 0; i < 52; i++) {
        inst->params.deckCards[i] = randchoice_simple(inst, R_Erratic, CARDS);
    }
    sort_deck(inst->params.deckCards, inst->params.deckSize);
}

// Copy a length-prefixed list into a plain array.
__device__ inline void copy_cards(item to[], const item* from) {
    for (int i = 0; i < from[0]; i++) to[i] = from[i + 1];
}

// Copy the base deck cards into a separate array for the shuffler.
__device__ inline void init_deck(instance* inst, item out[]) {
    if (inst->params.deckCards[0] == RETRY) {
        if (inst->params.deck == Erratic_Deck) {
            init_erratic_deck(inst);
            inst->params.deckSize = 52;
        } else if (inst->params.deck == Abandoned_Deck) {
            copy_cards(inst->params.deckCards, ABANDONED_DECK_ORDER);
            inst->params.deckSize = ABANDONED_DECK_ORDER[0];
        } else if (inst->params.deck == Checkered_Deck) {
            copy_cards(inst->params.deckCards, CHECKERED_DECK_ORDER);
            inst->params.deckSize = CHECKERED_DECK_ORDER[0];
        } else {
            copy_cards(inst->params.deckCards, DECK_ORDER);
            inst->params.deckSize = DECK_ORDER[0];
        }

        if (inst->params.deck == Painted_Deck) inst->params.handSize = 10;
    }

    for (int index = 0; index < inst->params.deckSize; index++) {
        out[index] = inst->params.deckCards[index];
    }
}

__device__ inline void set_deck(instance* inst, item deck) {
    inst->params.deck = deck;
    if (deck == Zodiac_Deck) {
        activate_voucher(inst, Planet_Merchant);
        activate_voucher(inst, Tarot_Merchant);
    }
}

__device__ inline void set_stake(instance* inst, item stake) {
    inst->params.stake = stake;
}

__device__ inline void shuffle_deck(instance* inst, item deck[], int ante) {
    init_deck(inst, deck);
    inst->rng = randomseed(get_node_child(inst, NP(N_Type, R_Shuffle_New_Round, N_Ante, ante)));
    for (int i = inst->params.deckSize - 1; i >= 1; i--) {
        int x = (int)l_randint(&inst->rng, 1, i + 1) - 1;
        item temp = deck[i];
        deck[i] = deck[x];
        deck[x] = temp;
    }
}

__device__ inline void next_hand_drawn(instance* inst, item hand[], int ante) {
    item deck[52];
    shuffle_deck(inst, deck, ante);

    int deckSize = inst->params.deckSize;
    int handSize = inst->params.handSize;
    for (int i = 0; i < handSize; i++) {
        hand[i] = deck[deckSize - (handSize - i)];
    }
}

// Note: generated once for every blind, regardless of whether it has an Orbital Tag.
__device__ inline item next_orbital_tag(instance* inst) {
    int totalUnlockedHands = 0;
    item unlockedHands[13];
    unlockedHands[0] = RETRY;

    for (int i = 1; i <= POKER_HANDS[0]; i++) {
        if (!inst->locked[POKER_HANDS[i]]) {
            totalUnlockedHands++;
            unlockedHands[totalUnlockedHands] = POKER_HANDS[i];
        }
    }
    unlockedHands[0] = totalUnlockedHands;  // element 0 holds the list length

    return randchoice_simple_dynamic(inst, R_Orbital_Tag, unlockedHands);
}
