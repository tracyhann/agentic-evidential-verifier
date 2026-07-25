# Agentic Evidential Verifier

Evidential Deep Learning (EDL) **gated belief-state memory** for long-horizon retrieval agents, with a
faithful **CompactionRL** baseline on the same backbone. An evidential update controller models
uncertainty over each candidate state edit and admits only well-supported atomic claims into a bounded,
structured belief state — instead of folding every observation into a growing free-form summary.

## Headline result

On multi-hop QA in 16-question sessions (Qwen3-4B, single RTX 5090):

- **Clean accuracy: parity** with a fairly-configured CompactionRL (F1 23.9 vs 23.4, n.s.; robust
  across F1 / EM / lenient / LLM-judge).
- **Poison robustness: a significant win** — the gated state adopts a planted lie at **half the rate**
  on like-for-like committed answers (10.7% vs 19.4%, paired −8.7, 95% CI excludes 0).
- **Efficiency: structural** — bounded context (~590 tok, flat across the horizon) vs. a summary that
  grows; zero summarization compute; full answer coverage.
- **Honest negative:** clean accuracy does **not** exceed the baseline — a bounded atomic-claim state
  cannot synthesize multi-hop evidence like a free-form RL-trained summary, and this ceiling survived
  four independent attempts to break it.

Full write-up: [`report/MASTER_REPORT.md`](report/MASTER_REPORT.md) (architecture, all experiments,
findings, open questions, ranked next experiments). Detailed running log:
[`report/REPORT_EDL4.md`](report/REPORT_EDL4.md). Paper plan: [`report/PAPER_PLAN.md`](report/PAPER_PLAN.md).

## Repository layout

```
compactionrl/     core library: belief state, EDL cascade, rollout/session engines, PPO trainer
scripts/          train.py, probe_sessions.py, evaluate.py, poison/analysis pipelines (*.sh drivers)
report/           experiment reports (MASTER_REPORT.md is the entry point)
design-docs/      design notes
data/             experimental splits (train/dev/cal .jsonl); large corpus + embeddings are gitignored
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

**Not included in the repo (regenerate / download):**
- `models/aev-edl-heads/` — the pretrained EDL cascade heads (HuggingFace: `SingleBicycle/aev-edl-heads`).
- `data/corpus.jsonl` and `data/corpus_emb.pt` — the retrieval corpus (HotpotQA-derived) and its cached
  dense embeddings (rebuilt on first dense run).

## Running

```bash
# Train the EDL belief agent (terminal reward, soft/dynamic representation)
python scripts/train.py --method belief --belief_soft --atomizer v2 --steps 60 \
    --model_name Qwen/Qwen3-4B --out_dir runs_4b/beliefrl

# Train the CompactionRL baseline
python scripts/train.py --method compaction --steps 60 --model_name Qwen/Qwen3-4B --out_dir runs_4b/compactionrl

# Long-horizon (k=16 session) eval
python scripts/probe_sessions.py --protocol belief --belief_soft --k 16 --n_sessions 18 \
    --ckpt runs_4b/beliefrl/policy_final.pt --out runs_4b/eval.json
```

The `scripts/*.sh` files are the detached experiment drivers used to produce the reports (each is
checkpoint-guarded and resumable).

## Method (one paragraph)

Each turn, the acting window is rebuilt as `system + serialized beliefs + last action`; the RL policy
emits one action (`<search>` or `<answer>`). Raw observations never enter the window — they are atomized
into title-prefixed claims, gated by a frozen three-head EDL cascade (admission / merge / relation),
and folded into a bounded belief list (fixed 12-item or a soft total-token budget with value-per-token
eviction). Only the acting policy is RL-trained (PPO, terminal F1 reward); the cascade is frozen. See
`report/MASTER_REPORT.md §1` for details.

## Notes

- Single-GPU (32 GB) 4B recipe: bottom-layer freezing + PagedAdamW8bit + two-pass residency swap.
- LLM-judge metric uses the same backbone (self-judge caveat, flagged throughout).
