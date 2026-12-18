"""Check the cross-evaluation table and the ranking reversal from the published CSV (no GPU needed).

    python3 scripts/verify_rankings.py logs/simpat/crosseval/crosseval.csv

Checks that every (world, policy, push) key occurs once and that all 150 are present, prints the
forward tracking error per world and condition (mean over seeds, 0.5 m/s runs), the A-C and B-E
reversals between the nominal worlds B and E with every seed and with each seed left out, and the
condition chosen by the mean and the worst-case error over worlds B/E and over all five worlds.
"""

from __future__ import annotations

import csv
import statistics as st
import sys
from collections import Counter

CONDS, SEEDS, WORLDS = "ABCDE", (42, 43, 44), "ABCDE"


def main(path: str) -> None:
    rows = list(csv.DictReader(open(path)))
    keys = Counter((r["world"], r["policy"], float(r["push_dv"])) for r in rows)
    dup = [k for k, n in keys.items() if n > 1]
    expected = {(w, f"{c}-s{s}", p) for w in WORLDS for c in CONDS for s in SEEDS for p in (0.5, 0.8)}
    missing = expected - set(keys)
    if dup or missing:
        sys.exit(f"duplicate keys: {dup}\nmissing keys: {sorted(missing)}")
    print(f"{len(rows)} rows, all {len(expected)} keys present once")

    err = {(r["world"], r["condition"], int(r["seed"])): float(r["err_vx"])
           for r in rows if float(r["push_dv"]) == 0.5}

    def cond_err(w: str, c: str, seeds=SEEDS) -> float:
        return st.mean(err[w, c, s] for s in seeds)

    print("\nforward tracking error [m/s], rows = world, columns = condition (mean over seeds)")
    print("     " + "".join(f"{c:>9}" for c in CONDS))
    for w in WORLDS:
        print(f"  {w}  " + "".join(f"{cond_err(w, c):9.4f}" for c in CONDS))

    print("\nreversal between nominal worlds B and E (difference, negative = first condition better)")
    for a, b in (("A", "C"), ("B", "E")):
        for left_out in (None, *SEEDS):
            seeds = tuple(s for s in SEEDS if s != left_out)
            dB = cond_err("B", a, seeds) - cond_err("B", b, seeds)
            dE = cond_err("E", a, seeds) - cond_err("E", b, seeds)
            tag = "all seeds" if left_out is None else f"without {left_out}"
            ok = "reversal" if dB < 0 < dE else "NO reversal"
            print(f"  {a}-{b} {tag:>12}: world B {dB:+.4f}, world E {dE:+.4f}  {ok}")

    print("\nselection of a condition (lowest mean / lowest worst-case error)")
    for name, worlds in (("worlds B, E", "BE"), ("five worlds", WORLDS)):
        for left_out in (None, *SEEDS):
            seeds = tuple(s for s in SEEDS if s != left_out)
            per = {c: [cond_err(w, c, seeds) for w in worlds] for c in CONDS}
            mean_c = min(CONDS, key=lambda c: st.mean(per[c]))
            worst_c = min(CONDS, key=lambda c: max(per[c]))
            tag = "all seeds" if left_out is None else f"without {left_out}"
            print(f"  {name:>11} {tag:>12}: mean {mean_c} ({st.mean(per[mean_c]):.4f}), "
                  f"worst case {worst_c} ({max(per[worst_c]):.4f})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "logs/simpat/crosseval/crosseval.csv")
