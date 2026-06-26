# Real (non-synthetic) dependency cases — AVeriTeC test (nli)

Natural same-source-dependency subset: **254** claims (mean 3.7 evidence nodes → 2.3 effective independent units; 1.4 redundant collapsed).

| metric | naive | corrected |
|---|---|---|
| ECE ↓ | 0.405 | 0.359 |
| Brier ↓ | 0.975 | 0.926 |
| NLL ↓ | 1.751 | 1.648 |
| mean max-prob (overconfidence) ↓ | 0.667 | 0.619 |

AVeriTeC Conflicting/Cherrypicking claims (**37**, real conflict): conflict kept (refute+conflict ≥ support) — naive **0.757** vs corrected **0.784**.