"""Eval-only long-horizon probe: run a trained checkpoint on K-question sessions and
report accuracy by session POSITION. If the compaction baseline degrades with position,
we've found the regime where context management matters (go); if flat, no headroom (stop).
"""
import argparse
import json
import os
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from compactionrl.config import Config
from compactionrl.models import load_policy, load_tokenizer
from compactionrl.retrieval import GlobalBM25, load_corpus
from compactionrl.session_rollout import SessionEngine

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--protocol", choices=["compacted", "single", "belief", "memory", "hybrid"], default="compacted")
    ap.add_argument("--mem_mode", choices=["m1","m2"], default="m1")
    ap.add_argument("--k", type=int, default=8, help="questions per session")
    ap.add_argument("--n_sessions", type=int, default=25)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--model_name", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--retriever", choices=["bm25","dense"], default="bm25")
    ap.add_argument("--atomizer", choices=["v1","v2"], default="v1")
    ap.add_argument("--max_turns_per_q", type=int, default=6)
    ap.add_argument("--max_compactions", type=int, default=None, help="per-question compaction cap (fairness ablation)")
    ap.add_argument("--belief_soft", action="store_true", help="dynamic belief budget: variable-length claims + value-per-token eviction")
    ap.add_argument("--belief_budget_words", type=int, default=None)
    ap.add_argument("--answer_gate", action="store_true", help="evidential answer-gate: block under-evidenced answers")
    ap.add_argument("--answer_gate_tau", type=float, default=None)
    ap.add_argument("--derived_beliefs", action="store_true", help="synthesize high-mass derived beliefs from atomic claims")
    args = ap.parse_args()

    cfg = Config()
    cfg.model_name = args.model_name
    cfg.compaction = args.protocol == "compacted"
    cfg.atomizer = args.atomizer
    cfg.belief_soft = args.belief_soft
    if args.belief_budget_words is not None:
        cfg.belief_budget_words = args.belief_budget_words
    cfg.answer_gate = args.answer_gate
    if args.answer_gate_tau is not None:
        cfg.answer_gate_tau = args.answer_gate_tau
    cfg.derived_beliefs = args.derived_beliefs
    if args.max_compactions is not None:
        cfg.max_compactions = args.max_compactions
    if "Qwen3" in cfg.model_name:
        cfg.no_think = True


    tok = load_tokenizer(cfg.model_name)
    policy = load_policy(cfg.model_name, dtype=torch.bfloat16)
    if args.ckpt:
        policy.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True)["policy"], strict=False)
    policy.eval()

    if args.retriever == "dense":
        from compactionrl.dense_retrieval import DenseSearcher
        searcher = DenseSearcher(load_corpus(os.path.join(ROOT, "data/corpus.jsonl")))
    else:
        searcher = GlobalBM25(load_corpus(os.path.join(ROOT, "data/corpus.jsonl")))

    data = [json.loads(l) for l in open(os.path.join(ROOT, "data/dev.jsonl"))]
    rng = __import__("random").Random(args.seed)
    pool = data[: args.k * args.n_sessions]
    rng.shuffle(pool)
    sessions = [pool[i * args.k:(i + 1) * args.k] for i in range(args.n_sessions)]
    sessions = [s for s in sessions if len(s) == args.k]   # drop short trailing session if data ran out
    if len(sessions) < args.n_sessions:
        print(f"[warn] only {len(sessions)}/{args.n_sessions} full sessions available "
              f"(need {args.k * args.n_sessions} rows, dev.jsonl has {len(data)})", flush=True)

    if args.protocol == "belief":
        from compactionrl.edl import EDLCascade
        from compactionrl.session_belief import SessionBeliefEngine
        eng = SessionBeliefEngine(policy, tok, cfg, searcher, EDLCascade(conformal=cfg.edl_conformal),
                                   max_turns_per_q=args.max_turns_per_q, oracle=args.oracle)
    elif args.protocol == "memory":
        from compactionrl.edl import EDLCascade
        from compactionrl.session_memory import SessionMemoryEngine
        eng = SessionMemoryEngine(policy, tok, cfg, searcher, EDLCascade(conformal=cfg.edl_conformal),
                                   max_turns_per_q=args.max_turns_per_q, mem_mode=args.mem_mode, oracle=args.oracle)
    elif args.protocol == "hybrid":
        from compactionrl.edl import EDLCascade
        from compactionrl.session_hybrid import SessionHybridEngine
        eng = SessionHybridEngine(policy, tok, cfg, searcher, EDLCascade(conformal=cfg.edl_conformal),
                                   max_turns_per_q=args.max_turns_per_q, mem_mode=args.mem_mode, oracle=args.oracle)
    else:
        eng = SessionEngine(policy, tok, cfg, searcher)
    recs = []
    for s in range(0, len(sessions), args.batch):
        recs.extend(eng.run(sessions[s:s + args.batch]))

    # aggregate by position
    by_pos = {}
    for r in recs:
        d = by_pos.setdefault(r.pos, {"f1": 0, "em": 0, "ans": 0, "wt": 0, "nc": 0, "n": 0})
        d["f1"] += r.f1; d["em"] += r.em; d["ans"] += r.answered
        d["wt"] += r.win_tokens; d["nc"] += r.n_comp; d["n"] += 1
    out = {"protocol": args.protocol, "k": args.k, "n_sessions": args.n_sessions, "by_pos": {},
           "records": [[r.session, r.pos, r.f1, r.em, int(r.answered), r.win_tokens] for r in recs]}
    print(f"pos   n   F1     EM   answ%  win_tok  comps")
    for pos in sorted(by_pos):
        d = by_pos[pos]; n = d["n"]
        row = {"n": n, "f1": d["f1"]/n, "em": d["em"]/n, "answered": d["ans"]/n,
               "win_tokens": d["wt"]/n, "n_comp": d["nc"]/n}
        out["by_pos"][pos] = row
        print(f"{pos:2d}  {n:3d}  {row['f1']*100:5.1f}  {row['em']*100:5.1f}  {row['answered']*100:4.0f}   {row['win_tokens']:6.0f}   {row['n_comp']:.1f}")
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    p0 = out["by_pos"].get(0, {}).get("f1", 0) * 100
    pl = out["by_pos"].get(max(by_pos), {}).get("f1", 0) * 100
    print(f"\nposition-0 F1 {p0:.1f} -> position-{max(by_pos)} F1 {pl:.1f}  (delta {pl-p0:+.1f})")


if __name__ == "__main__":
    main()
