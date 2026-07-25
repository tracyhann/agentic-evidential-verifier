"""Publication-grade analysis for the Report-4 long-horizon sweep (scripts/run_edl4_pipeline.sh).

For each of the 6 arms x 2 seeds, loads probe_sessions.py's per-record dump
[session, pos, f1, em, answered, win_tokens] and reports:
  - marginal F1/EM/context-cost (mean window tokens) with bootstrap 95% CIs
  - by-position degradation (F1 at pos 0 vs last position) -- the long-horizon headline
  - paired bootstrap deltas vs the compaction baseline, matched by (seed, session, pos)
    (sessions are seed-aligned across arms: same --seed => identical shuffled session content)
"""
import argparse
import glob
import json
import os
import random

ARMS = ["compaction", "belief_term_v2", "belief_step_v2", "edl_norl", "summarize_only", "fifo"]


def load_arm(d, name):
    recs = []
    for f in sorted(glob.glob(os.path.join(d, f"{name}_s*.json"))):
        seed = int(f.split("_s")[-1].split(".json")[0])
        data = json.load(open(f))
        for (sid, pos, f1, em, answered, wt) in data["records"]:
            recs.append({"seed": seed, "sid": sid, "pos": pos, "f1": f1, "em": em,
                         "answered": answered, "wt": wt})
    return recs


def boot(vals, it=3000):
    if not vals:
        return 0.0, 0.0, 0.0
    n = len(vals)
    m = sum(vals) / n
    bs = sorted(sum(vals[random.randrange(n)] for _ in range(n)) / n for _ in range(it))
    return m, bs[int(0.025 * it)], bs[int(0.975 * it)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()

    by_arm = {a: load_arm(args.dir, a) for a in ARMS}
    by_arm = {a: r for a, r in by_arm.items() if r}

    print("=" * 78)
    print("MARGINAL RESULTS (all seeds pooled; 95% bootstrap CI; x100)")
    print("=" * 78)
    print(f"{'arm':16} {'n':>5} {'F1':>18} {'EM':>18} {'ctx tokens (cost)':>20}")
    for a in ARMS:
        r = by_arm.get(a)
        if not r:
            print(f"{a:16}  (missing)")
            continue
        f1m, f1lo, f1hi = boot([x["f1"] for x in r])
        emm, emlo, emhi = boot([x["em"] for x in r])
        wtm = sum(x["wt"] for x in r) / len(r)
        print(f"{a:16} {len(r):5d}  {f1m*100:5.1f} [{f1lo*100:5.1f},{f1hi*100:5.1f}]  "
              f"{emm*100:5.1f} [{emlo*100:5.1f},{emhi*100:5.1f}]   {wtm:8.0f} tok")

    print()
    print("=" * 78)
    print("BY-POSITION F1 (long-horizon degradation curve)")
    print("=" * 78)
    max_pos = max((x["pos"] for r in by_arm.values() for x in r), default=0)
    header = "arm             " + "".join(f"pos{p:<3}" for p in range(max_pos + 1))
    print(header)
    for a in ARMS:
        r = by_arm.get(a)
        if not r:
            continue
        row = f"{a:16}"
        for p in range(max_pos + 1):
            v = [x["f1"] for x in r if x["pos"] == p]
            row += f"{(sum(v)/len(v)*100 if v else float('nan')):5.1f} " if v else "  -   "
        print(row)
        p0 = [x["f1"] for x in r if x["pos"] == 0]
        pl = [x["f1"] for x in r if x["pos"] == max_pos]
        if p0 and pl:
            d = sum(pl) / len(pl) * 100 - sum(p0) / len(p0) * 100
            print(f"{'':16}  pos0->pos{max_pos} delta: {d:+.1f}")

    print()
    print("=" * 78)
    print("PAIRED BOOTSTRAP vs compaction baseline (matched by seed+session+pos)")
    print("=" * 78)
    base = {(x["seed"], x["sid"], x["pos"]): x for x in by_arm.get("compaction", [])}
    for a in ARMS:
        if a == "compaction" or a not in by_arm:
            continue
        arm = {(x["seed"], x["sid"], x["pos"]): x for x in by_arm[a]}
        keys = set(base) & set(arm)
        if not keys:
            print(f"  {a:16}: no overlapping keys with compaction")
            continue
        for m in ("f1", "em"):
            d = [arm[k][m] - base[k][m] for k in keys]
            mm, lo, hi = boot(d)
            sig = "SIG" if (lo > 0 or hi < 0) else "n.s."
            print(f"  {a:16} {m:3} (n={len(keys):4d}): {mm*100:+5.1f} [{lo*100:+5.1f},{hi*100:+5.1f}] {sig}")

    print()
    print("=" * 78)
    print("CONTEXT COST BY POSITION (mean window tokens fed to policy each turn)")
    print("=" * 78)
    print(header)
    for a in ARMS:
        r = by_arm.get(a)
        if not r:
            continue
        row = f"{a:16}"
        for p in range(max_pos + 1):
            v = [x["wt"] for x in r if x["pos"] == p]
            row += f"{(sum(v)/len(v) if v else float('nan')):5.0f} " if v else "  -   "
        print(row)


if __name__ == "__main__":
    main()
