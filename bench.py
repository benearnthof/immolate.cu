#!/usr/bin/env python3
"""Grid search over -g (blocks) and -t (threads per block) for the immolate CUDA binary.

Usage:
    python3 bench.py ./immolate                  # default grid
    python3 bench.py ./immolate -n 500000000 -r 3
Writes bench_results.csv and prints the results sorted by throughput.
"""
import argparse, csv, re, subprocess, sys, time

p = argparse.ArgumentParser()
p.add_argument("binary")
p.add_argument("-n", type=int, default=300_000_000, help="seeds per run")
p.add_argument("-r", type=int, default=3, help="repeats per config (best is kept)")
p.add_argument("--blocks", type=int, nargs="+",
               default=[64, 128, 256, 512, 768, 1024, 1536, 2048, 4096, 8192])
p.add_argument("--threads", type=int, nargs="+",
               default=[32, 64, 96, 128, 192, 256, 384, 512, 1024])
p.add_argument("-d", type=int, default=0, help="CUDA device id")
p.add_argument("-c", type=int, default=2,
               help="cutoff passed to the binary; use a value above every possible score so nothing prints")
args = p.parse_args()

DONE = re.compile(r"Done in ([0-9.]+)s")


def run(g, t):
    # Default -c 2: the perkeo filter never scores above 1, so nothing is printed and
    # printf traffic does not distort the timing. Pass -c 500 for the speedrun filters.
    cmd = [args.binary, "-n", str(args.n), "-c", str(args.c), "-g", str(g), "-t", str(t), "-d", str(args.d)]
    t0 = time.perf_counter()
    out = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    m = DONE.search(out.stdout)
    if out.returncode != 0 or not m:
        return None, wall, (out.stderr or out.stdout).strip().splitlines()[-1:]
    return float(m.group(1)), wall, None


print("warm-up run...", flush=True)
run(512, 128)

rows = []
for g in args.blocks:
    for t in args.threads:
        best, best_wall, err = None, None, None
        for _ in range(args.r):
            k, wall, e = run(g, t)
            if k is None:
                err = e
                break
            if best is None or k < best:
                best, best_wall = k, wall
        if best is None:
            print(f"g={g:5d} t={t:5d}  FAILED {err}", flush=True)
            rows.append((g, t, g * t, "", "", ""))
            continue
        rate = args.n / best
        print(f"g={g:5d} t={t:5d}  threads={g*t:8d}  {best:7.3f}s  {rate/1e6:7.2f} M seeds/s", flush=True)
        rows.append((g, t, g * t, best, round(best_wall, 3), round(rate)))

with open("bench_results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["blocks", "threads_per_block", "total_threads", "kernel_s", "process_wall_s", "seeds_per_s"])
    w.writerows(rows)

ok = sorted([r for r in rows if r[5] != ""], key=lambda r: -r[5])
print("\nTop 10:")
for g, t, tot, k, wall, rate in ok[:10]:
    print(f"  -g {g:5d} -t {t:4d}  {rate/1e6:7.2f} M seeds/s")
print("\nSaved bench_results.csv")
