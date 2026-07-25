"""Aggregate eval jsons + training curves for a runs directory. Prints JSON to stdout."""

import argparse
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="runs")
args = ap.parse_args()
d = os.path.join(ROOT, args.dir)

out = {"evals": {}, "training": {}}
for f in sorted(glob.glob(os.path.join(d, "eval_*.json"))):
    name = os.path.basename(f)[5:-5]
    try:
        j = json.load(open(f))
        out["evals"][name] = j.get("aggregate", j)
    except Exception as e:
        out["evals"][name] = {"error": str(e)}

for mf in sorted(glob.glob(os.path.join(d, "*/metrics.jsonl"))):
    run = os.path.basename(os.path.dirname(mf))
    rows = [json.loads(l) for l in open(mf)]
    if not rows:
        continue
    k = min(5, len(rows))
    first, last = rows[:k], rows[-k:]

    def avg(rs, key):
        vals = [r[key] for r in rs if key in r]
        return round(sum(vals) / len(vals), 4) if vals else None

    out["training"][run] = {
        "steps": len(rows),
        "reward": [avg(first, "reward"), avg(last, "reward")],
        "em": [avg(first, "em"), avg(last, "em")],
        "turns": [avg(first, "turns"), avg(last, "turns")],
        "compactions": [avg(first, "compactions"), avg(last, "compactions")],
        "entropy": [avg(first, "entropy"), avg(last, "entropy")],
        "b_admitted": [avg(first, "b_admitted"), avg(last, "b_admitted")],
        "b_quarantined": [avg(first, "b_quarantined"), avg(last, "b_quarantined")],
        "shaped_reward": [avg(first, "shaped_reward"), avg(last, "shaped_reward")],
        "sec_per_step": avg(last, "t_total"),
    }

print(json.dumps(out, indent=2))
