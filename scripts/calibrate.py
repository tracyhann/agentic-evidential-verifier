"""Calibration: base-model tool compliance / F1 / compaction rate across
model size and sampling temperature. Informs scaled-replication settings."""

import json
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from compactionrl.config import Config
from compactionrl.env import SearchEnv
from compactionrl.models import load_policy, load_tokenizer
from compactionrl.rollout import RolloutEngine

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 32

with open(os.path.join(ROOT, "data/cal.jsonl")) as f:
    data = [json.loads(l) for l in f][:N]

results = []
for model_name in ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]:
    tok = load_tokenizer(model_name)
    policy = load_policy(model_name)
    policy.eval()
    for temp in [1.0, 0.7]:
        cfg = Config()
        cfg.model_name = model_name
        cfg.temperature = temp
        engine = RolloutEngine(policy, tok, cfg)
        torch.manual_seed(0)
        t0 = time.time()
        rolls = engine.run(data)
        dt = time.time() - t0
        # tool compliance: fraction of turns that were valid actions
        n_valid = n_turns = 0
        for r in rolls:
            for w in r.windows:
                text = tok.decode(w.ids)
                n_valid += text.count("<search>") + (1 if r.pred is not None else 0)
            n_turns += r.n_turns
        m = {
            "model": model_name.split("/")[-1],
            "temp": temp,
            "f1": round(sum(r.f1 for r in rolls) / N, 3),
            "em": round(sum(r.em for r in rolls) / N, 3),
            "answered": round(sum(r.answered for r in rolls) / N, 3),
            "stopped_budget": round(sum(r.stopped_budget for r in rolls) / N, 3),
            "compactions": round(sum(r.n_compactions for r in rolls) / N, 2),
            "comp_rate>=1": round(sum(r.n_compactions > 0 for r in rolls) / N, 3),
            "turns": round(n_turns / N, 2),
            "valid_actions_per_turn": round(n_valid / max(1, n_turns), 3),
            "time_s": round(dt, 1),
        }
        results.append(m)
        print(json.dumps(m), flush=True)
    del policy
    torch.cuda.empty_cache()

with open(os.path.join(ROOT, "runs/calibration.json"), "w") as f:
    json.dump(results, f, indent=2)
