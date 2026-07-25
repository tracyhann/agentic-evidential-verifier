"""Policy and critic construction. Critic = same pretrained backbone + scalar value head
(paper: 'we initialize the corresponding critic from the same model checkpoint')."""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer


def load_tokenizer(model_name: str):
    tok = AutoTokenizer.from_pretrained(model_name)
    return tok


def freeze_bottom(model, n_layers: int):
    """Freeze embeddings + bottom n transformer layers (4B memory recipe).

    fp32 weights + fp32 grads for a full 4B do not fit in 32GB; freezing the
    embedding (tied) and bottom layers keeps Adam/fp32 numerics for everything
    trained. Applied identically to every experimental arm.
    """
    if n_layers <= 0:
        return model
    base = model.backbone if hasattr(model, "backbone") else model.model
    emb = base.get_input_embeddings() if hasattr(base, "get_input_embeddings") else base.embed_tokens
    # frozen parts also drop to bf16: they receive no updates, so fp32 numerics
    # are irrelevant, and the memory freed is what lets 4B fp32 training fit
    for p in emb.parameters():
        p.requires_grad_(False)
    emb.to(torch.bfloat16)
    layers = base.layers if hasattr(base, "layers") else base.encoder.layer
    for layer in list(layers)[:n_layers]:
        for p in layer.parameters():
            p.requires_grad_(False)
        layer.to(torch.bfloat16)
    return model


def load_policy(model_name: str, device="cuda", freeze_layers: int = 0, dtype=torch.float32):
    # fp32 master weights for training (updates at lr ~1e-6 underflow in bf16);
    # inference-only callers (evaluate.py) pass bf16 to halve memory
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype, attn_implementation="sdpa"
    )
    freeze_bottom(model, freeze_layers)
    model.to(device)
    return model


class Critic(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(
            model_name, torch_dtype=torch.float32, attn_implementation="sdpa"
        )
        hidden = self.backbone.config.hidden_size
        self.value_head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, input_ids, attention_mask):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.value_head(h.float()).squeeze(-1)  # [B, L]


def policy_logprobs_and_entropy(policy, input_ids, attention_mask, tgt_rows, tgt_ids):
    """Log-probs (and entropy) of target tokens.

    tgt_rows: [N, 2] (batch_idx, position of token BEFORE target) — rows of hidden
    states that predict the targets. Applying lm_head only to those rows avoids
    materializing full-vocab logits over the whole sequence.
    """
    h = policy.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    sel = h[tgt_rows[:, 0], tgt_rows[:, 1]]           # [N, H]
    logps, ents = [], []
    chunk = 256  # keep [chunk, V] logits small to bound memory
    for s in range(0, sel.shape[0], chunk):
        logits = policy.lm_head(sel[s: s + chunk]).float()
        logp_all = torch.log_softmax(logits, dim=-1)
        logps.append(logp_all.gather(-1, tgt_ids[s: s + chunk].unsqueeze(-1)).squeeze(-1))
        with torch.no_grad():  # entropy is logging-only; keep it out of the graph
            ents.append(-(logp_all.detach().exp() * logp_all.detach()).sum(-1))
    return torch.cat(logps), torch.cat(ents)
