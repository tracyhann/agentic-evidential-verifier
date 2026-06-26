"""Small shared helpers: paths, seeding, logging."""
from __future__ import annotations

import logging
import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
ART = ROOT / "artifacts"
GRAPHS = ART / "graphs"
RESULTS = ART / "results"
FIGURES = ART / "figures"
TABLES = ART / "tables"
EMB = ART / "embeddings"

for _p in (ART, GRAPHS, RESULTS, FIGURES, TABLES, EMB):
    _p.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("[%(asctime)s] %(name)s: %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
