"""Provenance-Corrected Evidential Verification (AEV).

First-experiment implementation: a mechanism demonstration that
provenance-corrected evidential (Dirichlet/EDL) fusion controls artificial
evidence-mass inflation under controlled dependency stress, while remaining
sensitive to genuinely independent evidence and preserving independent conflict.

See project-plans/experiments/06-24/ for the component designs that this package
implements.
"""

STATES = ("support", "refute", "insufficient", "conflict")
STATE_INDEX = {s: i for i, s in enumerate(STATES)}
K_STATES = len(STATES)

__all__ = ["STATES", "STATE_INDEX", "K_STATES"]
