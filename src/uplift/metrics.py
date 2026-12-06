"""Evaluation of targeting policies on held-out randomised data.

A policy ranks users and treats the top fraction k. Because assignment in the
test set is random, the treated and control users inside that top fraction are
comparable, so their outcome difference estimates the uplift of the targeted
group:

    uplift(k)        = mean(Y | T=1, top k) - mean(Y | T=0, top k)
    incremental(k)   = uplift(k) * k * N        (extra outcomes per N users, budget k)

Uncertainty: the test rows are split into F random folds; per-fold sums per
score bin are bootstrapped over folds. That costs seconds on millions of rows
and resamples independent units (rows are iid under randomisation).
"""
from __future__ import annotations

import numpy as np

N_BINS = 100


def bin_counts(score, t, y, n_folds: int = 50, seed: int = 0):
    """Counts per (fold, score-percentile bin): n_t, y_t, n_c, y_c. Bin 0 = highest scores."""
    rng = np.random.default_rng(seed)
    jitter = rng.random(len(score)) * 1e-12  # break ties at random (matters for constant scores)
    order = np.argsort(-(score + jitter), kind="stable")
    ranks = np.empty(len(score), dtype=np.int64)
    ranks[order] = np.arange(len(score))
    b = (ranks * N_BINS // len(score)).astype(np.int64)
    fold = rng.integers(0, n_folds, len(score))
    out = np.zeros((n_folds, N_BINS, 4))
    for k, (mask, val) in enumerate([(t == 1, None), (t == 1, y), (t == 0, None), (t == 0, y)]):
        w = mask.astype(float) if val is None else (mask * val).astype(float)
        np.add.at(out[:, :, k], (fold, b), w)
    return out


def curve_from_counts(c):
    """Cumulative uplift and incremental outcomes per 1000 users for k = 1%..100%."""
    cum = np.cumsum(c.sum(axis=0) if c.ndim == 3 else c, axis=0)
    nt, yt, nc, yc = cum.T
    with np.errstate(invalid="ignore", divide="ignore"):
        uplift = yt / nt - yc / nc
    k = np.arange(1, N_BINS + 1) / N_BINS
    return {"k": k, "uplift": uplift, "incremental_per_1000": uplift * k * 1000}


def bootstrap(counts, n_boot: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    F = counts.shape[0]
    up, inc = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, F, F)
        cv = curve_from_counts(counts[idx].sum(axis=0))
        up.append(cv["uplift"])
        inc.append(cv["incremental_per_1000"])
    up, inc = np.array(up), np.array(inc)
    return {"uplift_lo": np.nanpercentile(up, 2.5, axis=0), "uplift_hi": np.nanpercentile(up, 97.5, axis=0),
            "inc_lo": np.nanpercentile(inc, 2.5, axis=0), "inc_hi": np.nanpercentile(inc, 97.5, axis=0),
            "inc_draws": inc}


def qini_area(curve):
    """Area between the policy's incremental curve and the random-targeting line (per 1000 users)."""
    k, inc = curve["k"], curve["incremental_per_1000"]
    random_line = inc[-1] * k
    return float(np.trapezoid(inc - random_line, k))


def ate(t, y):
    """Average treatment effect with a normal-approximation 95% interval."""
    y1, y0 = y[t == 1], y[t == 0]
    d = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    return {"ate": float(d), "lo": float(d - 1.96 * se), "hi": float(d + 1.96 * se),
            "rate_treated": float(y1.mean()), "rate_control": float(y0.mean()),
            "n_treated": int(len(y1)), "n_control": int(len(y0))}
