#!/usr/bin/env bash
# Regression test: perkeo_observatory by default, other filters through NAME.
#
#   ./regress.sh baseline [binary]   run the search and store the sorted result as the reference
#   ./regress.sh check    [binary]   run the same search and diff against the reference
#
# Env overrides: NAME (reference file prefix), REF_CUTOFF (-c, default 1), N (seeds, default 1892332261 = every seed up to length 6), G (blocks, default 128), T (threads, default 64)
#
# Results are sorted before saving/comparing, because threads print in a nondeterministic order.
# The set of seeds found does not depend on -g / -t, so a check may use different launch settings.
set -euo pipefail

MODE=${1:?usage: $0 baseline|check [binary]}
BIN=${2:-./immolate}
N=${N:-1892332261}
G=${G:-128}
T=${T:-64}
NAME=${NAME:-perkeo_observatory}
REF_CUTOFF=${REF_CUTOFF:-1}
REF=tests/${NAME}_n${N}.txt
mkdir -p tests

run() {
    # Keep only result lines of the form "SEED (score)"; drop banner/timing lines.
    "$BIN" -n "$N" -c "$REF_CUTOFF" -g "$G" -t "$T" | grep -E '^[0-9A-Z]+ \([0-9]+\)$' | LC_ALL=C sort
}

case "$MODE" in
baseline)
    run > "$REF"
    echo "Saved $(wc -l < "$REF") seeds to $REF (n=$N, -g $G -t $T)"
    echo "sha256: $(sha256sum "$REF" | cut -d' ' -f1)"
    ;;
check)
    [ -f "$REF" ] || { echo "No reference at $REF - run '$0 baseline' first"; exit 2; }
    TMP=$(mktemp)
    trap 'rm -f "$TMP"' EXIT
    run > "$TMP"
    if diff -u "$REF" "$TMP" > /dev/null; then
        echo "PASS: $(wc -l < "$TMP") seeds match $REF"
    else
        echo "FAIL: output differs from $REF"
        diff -u "$REF" "$TMP" | head -40
        echo "missing from new run: $(comm -23 "$REF" "$TMP" | wc -l)   extra in new run: $(comm -13 "$REF" "$TMP" | wc -l)"
        exit 1
    fi
    ;;
*)
    echo "usage: $0 baseline|check [binary]"; exit 2 ;;
esac