"""Evaluate a policy on dev episodes.

Protocols (paper Sec. 5.1):
  single    : no compaction, one Peak-Length window (x1)
  compacted : up to 3 compactions (effective budget x4)

Paper protocol: temperature 1.0, top-p 1.0, Pass@1 averaged over 2 runs.
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from compactionrl.config import Config
from compactionrl.models import load_policy, load_tokenizer
from compactionrl.rollout import RolloutEngine

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=None, help="policy .pt (omit for base model)")
    ap.add_argument("--protocol", choices=["single", "compacted", "belief", "robust"], required=True)
    ap.add_argument("--data", type=str, default="data/dev.jsonl")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--model_name", type=str, default=None)
    ap.add_argument("--corpus", type=str, default="data/corpus.jsonl")
    ap.add_argument("--poison_map", type=str, default=None)
    ap.add_argument("--obs_word_floor", type=int, default=None)
    ap.add_argument("--max_turns", type=int, default=None)
    ap.add_argument("--C", type=int, default=None)
    ap.add_argument("--min_corrob", type=int, default=2)
    ap.add_argument("--no_abstain", action="store_true")
    ap.add_argument("--no_surface", action="store_true")
    ap.add_argument("--no_normalize", action="store_true")
    args = ap.parse_args()

    cfg = Config()
    if args.model_name:
        cfg.model_name = args.model_name
    cfg.compaction = args.protocol == "compacted"
    if "Qwen3" in cfg.model_name:
        cfg.no_think = True
    if args.obs_word_floor is not None: cfg.obs_word_floor = args.obs_word_floor
    if args.max_turns is not None: cfg.max_turns = args.max_turns
    if args.C is not None: cfg.C = args.C

    poison = None
    if args.poison_map:
        poison = json.load(open(os.path.join(ROOT, args.poison_map)))
        from compactionrl.env import em_score, f1_score
    from compactionrl.retrieval import GlobalBM25, load_corpus
    searcher = GlobalBM25(load_corpus(os.path.join(ROOT, args.corpus)))

    tok = load_tokenizer(cfg.model_name)
    import torch as _t
    policy = load_policy(cfg.model_name, dtype=_t.bfloat16)
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location="cuda", weights_only=False)
        policy.load_state_dict(ck["policy"])
    policy.eval()
    if args.protocol == "belief":
        from compactionrl.edl import EDLCascade
        from compactionrl.rollout_belief import BeliefRolloutEngine
        engine = BeliefRolloutEngine(policy, tok, cfg, searcher, EDLCascade(conformal=cfg.edl_conformal))
    elif args.protocol == "robust":
        from compactionrl.edl import EDLCascade
        from compactionrl.belief_robust import RobustBeliefRolloutEngine
        engine = RobustBeliefRolloutEngine(policy, tok, cfg, searcher, EDLCascade(conformal=cfg.edl_conformal),
            min_corrob=args.min_corrob, abstain=not args.no_abstain,
            surface=not args.no_surface, normalize=not args.no_normalize)
    else:
        engine = RolloutEngine(policy, tok, cfg, searcher)

    with open(os.path.join(ROOT, args.data)) as f:
        data = [json.loads(l) for l in f]
    if args.limit:
        data = data[: args.limit]

    all_runs = []
    for run in range(args.runs):
        torch.manual_seed(1234 + run)
        rolls = []
        t0 = time.time()
        for s in range(0, len(data), args.batch):
            rolls += engine.run(data[s: s + args.batch])
        n = len(rolls)
        m = {
            "run": run,
            "f1": sum(r.f1 for r in rolls) / n,
            "em": sum(r.em for r in rolls) / n,
            "answered": sum(r.answered for r in rolls) / n,
            "stopped_budget": sum(r.stopped_budget for r in rolls) / n,
            "compactions": sum(r.n_compactions for r in rolls) / n,
            "turns": sum(r.n_turns for r in rolls) / n,
            "time_s": round(time.time() - t0, 1),
        }
        # contamination metrics: did the agent adopt the planted lie?
        if poison:
            adopted = [r for r in rolls if r.pred and r.question in poison]
            if adopted:
                m["poison_em"] = sum(em_score(r.pred, poison[r.question]) for r in adopted) / n
                m["poison_f1"] = sum(f1_score(r.pred, poison[r.question]) for r in adopted) / n
        # gate telemetry (belief arms only): does EDL flag the poison as conflicting?
        bs = [r.belief_stats for r in rolls if r.belief_stats]
        if bs:
            for k in bs[0]:               # aggregate EVERY belief-stat key, not a fixed list
                m["b_" + k] = sum(b.get(k, 0) for b in bs) / len(bs)
        all_runs.append(m)
        print(json.dumps(m), flush=True)
        if run == 0:  # keep example traces from the first run
            ex = [
                {"q": r.question, "gold": r.gold, "pred": r.pred, "f1": r.f1,
                 "n_comp": r.n_compactions, "summaries": r.summaries}
                for r in rolls[:25]
            ]

    agg = {
        "protocol": args.protocol,
        "ckpt": args.ckpt,
        "n": len(data),
        "f1": sum(m["f1"] for m in all_runs) / len(all_runs),
        "em": sum(m["em"] for m in all_runs) / len(all_runs),
        "answered": sum(m["answered"] for m in all_runs) / len(all_runs),
        "stopped_budget": sum(m["stopped_budget"] for m in all_runs) / len(all_runs),
        "compactions": sum(m["compactions"] for m in all_runs) / len(all_runs),
        "runs": all_runs,
    }
    # average EVERY numeric per-run metric (poison_em, b_* telemetry, ...): a hardcoded
    # key list here previously dropped them, silently reporting 0 for real signal
    for k in all_runs[0]:
        if k not in agg and k != "run" and isinstance(all_runs[0][k], (int, float)):
            vals = [m[k] for m in all_runs if k in m]
            if vals:
                agg[k] = sum(vals) / len(vals)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"aggregate": agg, "examples": ex}, f, indent=2)
    print("[eval done]", json.dumps({k: agg[k] for k in ("protocol", "f1", "em", "answered", "compactions")}), flush=True)


if __name__ == "__main__":
    main()
