"""Smoke test: rollouts with compaction + one PPO step; prints a full trace."""

import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from compactionrl.config import Config
from compactionrl.models import Critic, load_policy, load_tokenizer
from compactionrl.rollout import RolloutEngine
from compactionrl.trainer import PPOTrainer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

cfg = Config()
import os as _os; _os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
cfg.batch_size = 16
tok = load_tokenizer(cfg.model_name)
policy = load_policy(cfg.model_name)
critic = Critic(cfg.model_name).to("cuda")
engine = RolloutEngine(policy, tok, cfg)

with open(os.path.join(ROOT, "data/cal.jsonl")) as f:
    data = [json.loads(l) for l in f][: cfg.batch_size]

torch.manual_seed(0)
policy.eval()
t0 = time.time()
rolls = engine.run(data)
t_gen = time.time() - t0
print(f"\n=== {len(rolls)} rollouts in {t_gen:.1f}s ===")
print("compaction rate (>=1):", sum(r.n_compactions > 0 for r in rolls) / len(rolls))
print("avg compactions:", sum(r.n_compactions for r in rolls) / len(rolls))
print("answered:", sum(r.answered for r in rolls) / len(rolls))
print("stopped_budget:", sum(r.stopped_budget for r in rolls) / len(rolls))
print("avg turns:", sum(r.n_turns for r in rolls) / len(rolls))
print("mean F1:", sum(r.f1 for r in rolls) / len(rolls))
print("mean EM:", sum(r.em for r in rolls) / len(rolls))
print("windows/rollout:", sum(len(r.windows) for r in rolls) / len(rolls))
print("opt tokens/rollout:", sum(sum(w.n_opt for w in r.windows) for r in rolls) / len(rolls))

# show one trace with compaction if any
tr = next((r for r in rolls if r.n_compactions > 0), rolls[0])
print("\n=== SAMPLE TRACE (Q:", tr.question[:80], "| gold:", tr.gold, "| pred:", tr.pred, ") ===")
for wi, w in enumerate(tr.windows):
    print(f"\n--- window {wi} ({len(w.ids)} tokens, {w.n_opt} optimized) ---")
    print(tok.decode(w.ids)[-3000:])

print("\n=== TRAIN STEP ===")
trainer = PPOTrainer(policy, critic, cfg)
policy.train(); critic.train()
t0 = time.time()
stats = trainer.train_step(rolls)
print("train_step in", round(time.time() - t0, 1), "s:", json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in stats.items()}))
print("max mem GB:", round(torch.cuda.max_memory_allocated() / 1e9, 2))
