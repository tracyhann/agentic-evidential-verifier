"""Fast smoke: verify SessionBeliefTrainEngine emits valid trainable Rollouts before committing hours."""
import os, sys, json, random
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from compactionrl.config import Config
from compactionrl.models import load_policy, load_tokenizer
from compactionrl.retrieval import GlobalBM25, load_corpus
from compactionrl.edl import EDLCascade
from compactionrl.session_train_belief import SessionBeliefTrainEngine
from compactionrl.trainer import rollouts_to_samples
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg = Config(); cfg.model_name = "Qwen/Qwen3-4B"; cfg.no_think = True; cfg.arch = "belief"
cfg.belief_soft = True; cfg.session_train = True; cfg.session_k = 8
tok = load_tokenizer(cfg.model_name)
pol = load_policy(cfg.model_name, dtype=torch.bfloat16); pol.eval()
searcher = GlobalBM25(load_corpus(os.path.join(ROOT, "data/corpus.jsonl")))
eng = SessionBeliefTrainEngine(pol, tok, cfg, searcher, EDLCascade(conformal=cfg.edl_conformal), session_k=8)
data = [json.loads(l) for l in open(os.path.join(ROOT, "data/train.jsonl"))]
batch = random.Random(0).sample(data, 16)   # -> 2 sessions of 8
rolls = eng.run(batch)
assert len(rolls) > 0, "no rollouts emitted"
assert all(r.f1 == r.f1 for r in rolls), "NaN f1"          # NaN check
samples = [s for s in rollouts_to_samples(rolls) if len(s.opt_pos) > 0]
assert len(samples) > 0, "no trainable samples"
print(f"SMOKE_OK rollouts={len(rolls)} samples={len(samples)} "
      f"meanF1={sum(r.f1 for r in rolls)/len(rolls):.3f} answ={sum(r.answered for r in rolls)/len(rolls):.2f}")
