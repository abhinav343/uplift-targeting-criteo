"""Is treatment assignment predictable from the features? And does it change the conclusions?

In a perfect randomised experiment, no function of pre-treatment features predicts
assignment (AUC = 0.5), and every slice of a feature-based ranking keeps the overall
control share. This script

  1. fits a propensity model e(x) = P(T=1 | x) on the training split and reports its test AUC
     (with a bootstrap interval);
  2. re-estimates each policy's uplift at fixed budgets with inverse-propensity weights
     (Hajek estimator) and compares it with the unweighted estimate used in the main results.

Writes results/propensity.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uplift.data import FEATURES, load, split  # noqa: E402
from uplift.models import MODELS  # noqa: E402

BUDGETS = [0.05, 0.10, 0.20, 0.30, 0.50, 1.0]


def segment_uplift(score, t, y, w1, w0, budget):
    n = int(round(budget * len(score)))
    top = np.argsort(-score, kind="stable")[:n]
    tt, yy = t[top], y[top]
    naive = yy[tt == 1].mean() - yy[tt == 0].mean()
    a1, a0 = w1[top] * (tt == 1), w0[top] * (tt == 0)
    ipw = (a1 * yy).sum() / a1.sum() - (a0 * yy).sum() / a0.sum()
    return float(naive), float(ipw)


def main():
    df = load(ROOT / "data/criteo-research-uplift-v2.1.csv.gz")
    tr, va, te = split(df)
    del df
    Xtr, Xte = tr[FEATURES].values, te[FEATURES].values
    prop = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=63,
                                          min_samples_leaf=2000, random_state=0).fit(Xtr, tr.treatment.values)
    e = np.clip(prop.predict_proba(Xte)[:, 1], 0.02, 0.98)
    t, y = te.treatment.values, te.visit.values
    auc = roc_auc_score(t, e)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(50):
        idx = rng.integers(0, len(t), len(t) // 10)  # subsampled bootstrap, rescaled below
        boots.append(roc_auc_score(t[idx], e[idx]))
    sd = np.std(boots) / np.sqrt(10)
    res = {"propensity_auc_test": float(auc), "auc_ci95": [float(auc - 1.96 * sd), float(auc + 1.96 * sd)],
           "propensity_range_test": [float(np.percentile(e, 1)), float(np.percentile(e, 99))], "budgets": {}}
    print(f"propensity AUC on test: {auc:.4f} (+/- {1.96 * sd:.4f})")
    w1, w0 = 1 / e, 1 / (1 - e)
    for name, cls in MODELS.items():
        m = cls().fit(Xtr, tr.treatment.values, tr.visit.values)
        s = m.predict(Xte)
        for b in BUDGETS:
            nv, iw = segment_uplift(s, t, y, w1, w0, b)
            res["budgets"].setdefault(name, {})[str(b)] = {"naive": nv, "ipw": iw,
                                                          "naive_per_1000": nv * b * 1000, "ipw_per_1000": iw * b * 1000}
            print(f"{name:20s} budget {b:4.0%}: uplift naive {nv:.4f}  IPW {iw:.4f}")
    (ROOT / "results/propensity.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
