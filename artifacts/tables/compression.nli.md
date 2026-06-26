# Context compression — trace prefixes len=20 (nli, test)

- token reduction: **83.1%** (mean 20.0 → 3.4 nodes)
- corrected verdict preserved after compression: **0.918**
- conflict retention (our community-compress): **0.888** vs truncation baseline 0.600 (on 402 conflict traces)
- token reduction by regime: {'conflict': 0.906, 'healthy': 0.61, 'inflating': 0.955}