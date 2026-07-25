"""Train CompactionRL / RL-without-compaction on HotpotQA search episodes.

Usage:
  train.py --method compaction|truncation [--ablate_token_norm] [--ablate_cross_gae]
           --steps N --out_dir runs/X [--lr ...]

Supports checkpoint resume (runs survive interruption).
"""

import argparse
import json
import os
import random
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from compactionrl.config import Config
from compactionrl.models import Critic, load_policy, load_tokenizer
from compactionrl.rollout import RolloutEngine
from compactionrl.trainer import PPOTrainer, rollouts_to_samples

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def rollout_metrics(rollouts):
    n = len(rollouts)
    return {
        "reward": sum(r.reward for r in rollouts) / n,
        "f1": sum(r.f1 for r in rollouts) / n,
        "em": sum(r.em for r in rollouts) / n,
        "answered": sum(r.answered for r in rollouts) / n,
        "stopped_budget": sum(r.stopped_budget for r in rollouts) / n,
        "compactions": sum(r.n_compactions for r in rollouts) / n,
        "turns": sum(r.n_turns for r in rollouts) / n,
        "summary_chars": (
            sum(len(s) for r in rollouts for s in r.summaries)
            / max(1, sum(len(r.summaries) for r in rollouts))
        ),
        **belief_metrics(rollouts),
    }


def belief_metrics(rollouts):
    out = {}
    # shaped reward is logged for ANY arm using step-wise shaping (E1' compaction too);
    # previously this returned early for non-belief arms, hiding comprl_step's shaping
    shaped = [sum(r.seg_shaped) for r in rollouts if r.seg_shaped is not None]
    if shaped:
        out["shaped_reward"] = sum(shaped) / len(shaped)
    bs = [r.belief_stats for r in rollouts if r.belief_stats]
    if not bs:
        return out
    n = len(bs)
    keys = ("n_beliefs", "admitted", "ignored", "merged", "quarantined", "promoted", "conflicts")
    out.update({f"b_{k}": sum(b[k] for b in bs) / n for k in keys})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["compaction", "truncation", "belief"], required=True)
    ap.add_argument("--shaping_bonus", type=float, default=None)
    ap.add_argument("--atomizer", choices=["v1", "v2"], default=None)
    ap.add_argument("--belief_soft", action="store_true")
    ap.add_argument("--belief_budget_words", type=int, default=None)
    ap.add_argument("--answer_gate", action="store_true")
    ap.add_argument("--ent_coef", type=float, default=None)
    ap.add_argument("--derived_beliefs", action="store_true")
    ap.add_argument("--session_train", action="store_true")
    ap.add_argument("--session_k", type=int, default=None)
    ap.add_argument("--freeze_layers", type=int, default=None)
    ap.add_argument("--ablate_token_norm", action="store_true")
    ap.add_argument("--ablate_cross_gae", action="store_true")
    for f in ("steps", "batch_size", "seed", "save_every", "mb_tokens", "top_k",
              "C", "T_comp", "max_turns", "value_pretrain_steps", "vp_rollout_batches"):
        ap.add_argument(f"--{f}", type=int, default=None)
    for f in ("lr", "critic_lr", "temperature", "top_p"):
        ap.add_argument(f"--{f}", type=float, default=None)
    ap.add_argument("--model_name", type=str, default=None)
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()

    cfg = Config.from_args(args)
    cfg.arch = args.method
    cfg.compaction = args.method == "compaction"
    if "Qwen3" in cfg.model_name:
        cfg.no_think = True
    cfg.token_norm = not args.ablate_token_norm
    cfg.cross_gae = not args.ablate_cross_gae

    out = os.path.join(ROOT, cfg.out_dir)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(vars(args) | {"resolved": cfg.__dict__}, f, indent=2, default=str)

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)

    from compactionrl.retrieval import GlobalBM25, load_corpus
    print("[corpus] building BM25 index...", flush=True)
    searcher = GlobalBM25(load_corpus(os.path.join(ROOT, "data/corpus.jsonl")))
    print(f"[corpus] {len(searcher.docs)} docs", flush=True)

    tok = load_tokenizer(cfg.model_name)
    policy = load_policy(cfg.model_name, freeze_layers=cfg.freeze_layers)
    from compactionrl.models import freeze_bottom
    # critic stays on CPU here: rollouts (incl. value-pretrain collection) need
    # the GPU for the policy; PPOTrainer's phase methods swap residency as needed
    critic = freeze_bottom(Critic(cfg.model_name), cfg.freeze_layers)
    if cfg.arch == "belief":
        from compactionrl.edl import EDLCascade
        cascade = EDLCascade(conformal=cfg.edl_conformal)
        if getattr(cfg, "session_train", False):
            from compactionrl.session_train_belief import SessionBeliefTrainEngine
            engine = SessionBeliefTrainEngine(policy, tok, cfg, searcher, cascade,
                                              session_k=cfg.session_k)
        else:
            from compactionrl.rollout_belief import BeliefRolloutEngine
            engine = BeliefRolloutEngine(policy, tok, cfg, searcher, cascade,
                                         shaping_bonus=cfg.shaping_bonus)
    else:
        engine = RolloutEngine(policy, tok, cfg, searcher, shaping_bonus=cfg.shaping_bonus)
    trainer = PPOTrainer(policy, critic, cfg)
    n_train = sum(p_.numel() for p_ in policy.parameters() if p_.requires_grad)
    print(f"[model] trainable policy params: {n_train/1e9:.2f}B", flush=True)

    train_data = load_jsonl(os.path.join(ROOT, "data/train.jsonl"))
    rng = random.Random(cfg.seed + 1)

    start_step = 0
    ckpt_path = os.path.join(out, "ckpt_latest.pt")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["policy"])
        critic.load_state_dict(ck["critic"])
        trainer.opt_policy.load_state_dict(ck["opt_policy"])
        trainer.opt_critic.load_state_dict(ck["opt_critic"])
        start_step = ck["step"]
        print(f"[resume] from step {start_step}", flush=True)

    log_path = os.path.join(out, "metrics.jsonl")
    logf = open(log_path, "a")

    # ----------------------------------------------------------- value pretraining
    vp_flag = os.path.join(out, "value_pretrain_done")
    if start_step == 0 and not os.path.exists(vp_flag):
        print("[value-pretrain] collecting rollouts...", flush=True)
        policy.eval()
        vp_samples = []
        for b in range(cfg.vp_rollout_batches):
            batch = rng.sample(train_data, cfg.batch_size)
            rolls = engine.run(batch)
            vp_samples += [s for s in rollouts_to_samples(rolls) if len(s.opt_pos) > 0]
            print(f"[value-pretrain] batch {b}: {rollout_metrics(rolls)}", flush=True)
        vrng = random.Random(0)
        n_calls = max(1, cfg.value_pretrain_steps // cfg.value_epochs)
        for i in range(n_calls):
            sub = vrng.sample(vp_samples, min(len(vp_samples), 64))
            st = trainer.value_pretrain_step(sub)
            if i % 5 == 0:
                print(f"[value-pretrain] call {i} {st}", flush=True)
        critic.to("cpu")   # value-pretrain critic updates left the critic resident
        torch.cuda.empty_cache()
        policy.to("cuda")
        open(vp_flag, "w").write("done")
        torch.save({"policy": policy.state_dict(), "critic": critic.state_dict(),
                    "opt_policy": trainer.opt_policy.state_dict(),
                    "opt_critic": trainer.opt_critic.state_dict(), "step": 0}, ckpt_path)

    # ----------------------------------------------------------- RL loop
    for step in range(start_step, cfg.steps):
        t0 = time.time()
        torch.manual_seed(cfg.seed * 100000 + step)
        batch = rng.sample(train_data, cfg.batch_size)
        policy.eval()
        rolls = engine.run(batch)
        t_gen = time.time() - t0
        policy.train()
        critic.train()
        stats = trainer.train_step(rolls)
        rec = {
            "step": step,
            **rollout_metrics(rolls),
            **stats,
            "t_gen": round(t_gen, 1),
            "t_total": round(time.time() - t0, 1),
        }
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        print(f"[step {step}] " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        if (step + 1) % cfg.save_every == 0 or step + 1 == cfg.steps:
            torch.save({"policy": policy.state_dict(), "critic": critic.state_dict(),
                        "opt_policy": trainer.opt_policy.state_dict(),
                        "opt_critic": trainer.opt_critic.state_dict(), "step": step + 1},
                       ckpt_path)

    # atomic + verified save: a disk-full truncation of this file previously
    # destroyed a finished run
    final_path = os.path.join(out, "policy_final.pt")
    tmp_path = final_path + ".tmp"
    torch.save({"policy": policy.state_dict()}, tmp_path)
    torch.load(tmp_path, map_location="meta", weights_only=True)  # raises if truncated
    os.replace(tmp_path, final_path)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
