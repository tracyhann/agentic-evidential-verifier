"""Shared configuration for rollout + training."""

from dataclasses import dataclass, fields


@dataclass
class Config:
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    # ---- rollout / environment (paper Sec. 4.1 analogs)
    C: int = 768                 # context budget (paper: 64k / 80k). Calibrated (v6) so that
                                 # reading any real search observation blocks in-window answering:
                                 # evidence-based reward is reachable only through compaction.
                                 # Closed-book answering still fits -> truncation arm non-degenerate.
    T_comp: int = 144            # compaction threshold ~= max per-turn response (paper: 10240)
    k_recent: int = 2            # recent steps kept after compaction (paper default: 2)
    max_turns: int = 8           # interaction turns cap (paper: 250)
    obs_word_floor: int = 300    # min words returned per search (hard env: ~120 = ~top-1 doc)
    obs_max_docs: int = 4        # max docs per search
    max_compactions: int = 3     # paper: maximum 3 compaction operations
    max_new_turn: int = 128
    max_new_summary: int = 200
    # temp 0.7 (not paper's 1.0): Qwen2.5-1.5B degenerates under unfiltered temp-1.0
    # sampling (calibration: F1 0.069 @1.0 vs 0.109 @0.7). Same for all arms.
    temperature: float = 0.7
    top_p: float = 1.0
    top_k: int = 0
    compaction: bool = True      # False => truncation rollouts (RL w/o compaction)
    # ---- PPO (paper Sec. 5.1)
    batch_size: int = 48         # rollouts per PPO step (paper: 128)
    lr: float = 2e-6             # policy LR (paper: 2e-6)
    critic_lr: float = 3e-6      # critic LR (paper: 3e-6)
    eps_clip: float = 0.2        # assumed (not stated in paper)
    gamma: float = 1.0           # assumed (token-level RL convention)
    alpha: float = 1.5           # length-adaptive GAE alpha (paper: 1.5)
    grad_clip: float = 1.0       # assumed
    value_epochs: int = 2        # value updates per batch (paper: 2)
    token_norm: bool = True      # Eq. 12; False => segment-level averaging (ablation)
    cross_gae: bool = True       # Eq. 14; False => local GAE only (ablation)
    value_pretrain_steps: int = 50   # paper: 50
    vp_rollout_batches: int = 4      # rollout batches collected for value pretraining
    mb_tokens: int = 3072        # max (padded) tokens per training microbatch
    gen_batch: int = 24          # generation sub-batch cap (KV+prefill memory at 4B)
    # ---- 4B-scale + EDL experiment controls
    freeze_layers: int = 10      # freeze embeddings + bottom N layers (0 = full-param);
                                 # frozen parts run bf16. Memory recipe for 4B fp32
                                 # training on 32GB; identical for all arms
    paged_optim: bool = True     # PagedAdamW8bit (moments spill to RAM under pressure)
    no_think: bool = False       # append /no_think for Qwen3 hybrid-thinking models
    arch: str = "compaction"     # compaction | truncation | belief
    shaping_bonus: float = 0.0   # step-wise reward per first-time gold-support title (E3)
    atomizer: str = "v1"         # v1=word-truncate; v2=clause-split self-contained
    belief_soft: bool = False    # soft/dynamic belief budget: variable-length (non-truncated) claims,
                                 # bounded by a TOTAL token budget with value-per-token eviction
                                 # (replaces the fixed 12-count + fixed per-claim word cap)
    belief_budget_words: int = 380  # ~500 tokens; soft total-state bound when belief_soft=True
    answer_gate: bool = False    # evidential answer-gate: reject <answer> unless the belief state
                                 # holds a claim the admission head deems relevant to the question
                                 # (p_admit >= answer_gate_tau) -> forces search when under-evidenced.
                                 # Env-level hard gate (not a reward term) -> unhackable by RL.
    answer_gate_tau: float = 0.5 # admission p_admit threshold for "state supports an answer"
    ent_coef: float = 0.0        # entropy-bonus coefficient (>0 prevents policy collapse; Sec.10)
    derived_beliefs: bool = False # let the policy write a synthesized "derived belief" (1-line
                                 # combination of >=2 atomic claims) stored at high mass -> gives the
                                 # atomic store the cross-fact synthesis that free-form summary has
    session_train: bool = False  # train in the session regime (persistent state across session_k Qs)
    session_k: int = 8           # questions per training session when session_train=True
    edl_conformal: bool = True   # conformal per-batch tau (heads' model-card rule)
    # ---- run control
    steps: int = 100
    seed: int = 0
    save_every: int = 20
    out_dir: str = "runs/debug"

    @classmethod
    def from_args(cls, args):
        cfg = cls()
        for f in fields(cls):
            if hasattr(args, f.name) and getattr(args, f.name) is not None:
                setattr(cfg, f.name, getattr(args, f.name))
        return cfg
