# 02 — Learned local EDL scorer (end-to-end, trained by us)

## Purpose

Mode B currently uses an off-the-shelf NLI model (DeBERTa-MNLI-FEVER-ANLI) to
produce per-node evidence. A reviewer will ask whether the result is "just the
NLI model." We replace it with a **small EDL head we train ourselves** on top of
frozen embeddings, and show the inflation-correction story replicates. This makes
both the local scorer and the fusion learned-by-us.

## Model

```
z = projector(claim, evidence)         # frozen bge-small pair features (already cached)
r = MLP(z)                             # trainable, 2-layer
e = softplus(r)  (>=0)                 # evidence over {support, refute, insufficient}
alpha = 1 + e ; train with EDL loss    # aev.edl.make_edl_loss (Bayes-risk + annealed KL)
```

The 4th state (`conflict`) stays a fusion-level phenomenon; local head predicts 3.
Map to the 4-vector with conflict=0 (as the NLI mode does for clean nodes).

## Training data

| Source | Label | Use |
| ------ | ----- | --- |
| FEVER | sentence-level Supported/Refuted/NotEnoughInfo with gold evidence | primary; REAL per-evidence stance |
| AVeriTeC | claim-level verdict (weak per-evidence) | secondary / domain match |
| (fallback) distill from NLI | if FEVER download fails | clearly labelled as distillation |

Frozen encoder; only the head trains. Held out by claim id. Report local
accuracy/macro-F1 vs a softmax head and a majority baseline (scorer must beat
majority — acceptance criterion from `04-local-edl-scorer`).

## Plug-in and re-evaluation

Add `mode="learned"` to `aev.local_edl.local_evidence`. Re-run the full
predict→evaluate pipeline in this mode. Success = the headline inflation/
independent/conflict results hold (corrected ≈ flat slope, independent slope
positive, rare-refute retained) with OUR scorer, not just NLI.

## Metrics

| Metric | Desired |
| ------ | ------- |
| Local macro-F1 vs majority / softmax | beats both |
| Local calibration (ECE/Brier/NLL) clean vs stress | reported |
| Inflation slope (learned-scorer mode) naive vs corrected | corrected ≈ 0 (replicates NLI-mode finding) |
| Rare-refute retention (learned-scorer mode) | corrected flat |

## Acceptance

The correction's effect size is robust to the choice of local scorer: with our
trained EDL head the corrected inflation slope is ≥ 80% below naive, and rare
refute is retained — i.e. the contribution is the *fusion*, not the encoder.
