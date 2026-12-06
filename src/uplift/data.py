"""Load the Criteo Uplift Prediction Dataset v2.1 and split it.

13.98M rows from a randomised experiment: users were randomly assigned to be
targeted with advertising (treatment=1, about 85%) or held out (treatment=0).
Features f0..f11 are anonymised and recorded before assignment.

`exposure` (the user actually saw an ad) happens after assignment and only in
the treated group, so it must never be a model input. It is kept only for the
leakage demonstration.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [f"f{i}" for i in range(12)]
HF_URL = ("https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/"
          "criteo-research-uplift-v2.1.csv.gz")


def load(csv_gz: str | Path, cache: str | Path | None = None) -> pd.DataFrame:
    cache = Path(cache) if cache else Path(csv_gz).with_suffix("").with_suffix(".parquet")
    if cache.exists():
        return pd.read_parquet(cache)
    dtypes = {f: "float32" for f in FEATURES} | {c: "int8" for c in ["treatment", "conversion", "visit", "exposure"]}
    df = pd.read_csv(csv_gz, dtype=dtypes)
    df.to_parquet(cache, index=False)
    return df


def split(df: pd.DataFrame, seed: int = 0, train: float = 0.30, valid: float = 0.05):
    """Random row split (the experiment randomised users, so rows are exchangeable).

    The test share is large on purpose: uplift is a small difference between two
    small rates, and its sampling error dominates everything else.
    """
    rng = np.random.default_rng(seed)
    u = rng.random(len(df))
    tr = df[u < train]
    va = df[(u >= train) & (u < train + valid)]
    te = df[u >= train + valid]
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


def balance_table(df: pd.DataFrame) -> pd.DataFrame:
    """Standardised mean difference of each pre-treatment feature between arms.

    |SMD| < 0.1 is the usual threshold for "balanced". Randomisation should give
    values near zero; a large value would mean the split or the data is broken.
    """
    t, c = df[df.treatment == 1], df[df.treatment == 0]
    rows = []
    for f in FEATURES:
        sd = np.sqrt((t[f].var() + c[f].var()) / 2)
        rows.append({"feature": f, "mean_treated": t[f].mean(), "mean_control": c[f].mean(),
                     "smd": (t[f].mean() - c[f].mean()) / sd if sd > 0 else 0.0})
    return pd.DataFrame(rows)
