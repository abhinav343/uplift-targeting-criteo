"""Why a post-treatment feature breaks uplift evaluation.

`exposure` (the user saw an ad) can only be 1 for treated users. A model that uses
it ranks exposed treated users first, so its top segment contains almost no
control users. Inside that segment, treated and control are no longer comparable:
the randomisation that makes the evaluation valid is gone. In a healthy ranking,
every budget slice keeps the experiment's control share (about 15%).

Writes results/leakage.json and figures/leakage.svg.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uplift.data import FEATURES, load, split  # noqa: E402
from uplift.metrics import N_BINS, bin_counts  # noqa: E402
from uplift.models import TLearner  # noqa: E402


def control_share(score, t):
    c = bin_counts(score, t, np.zeros_like(t)).sum(axis=0)
    cum = np.cumsum(c, axis=0)
    return cum[:, 2] / (cum[:, 0] + cum[:, 2])


def main():
    df = load(ROOT / "data/criteo-research-uplift-v2.1.csv.gz")
    tr, _, te = split(df)
    del df
    t_tr, y_tr, t_te = tr.treatment.values, tr.visit.values, te.treatment.values
    leaky = TLearner().fit(np.column_stack([tr[FEATURES].values, tr.exposure.values]), t_tr, y_tr)
    s_leak = leaky.predict(np.column_stack([te[FEATURES].values, te.exposure.values]))
    honest = TLearner().fit(tr[FEATURES].values, t_tr, y_tr)
    s_hon = honest.predict(te[FEATURES].values)
    k = np.arange(1, N_BINS + 1)
    res = {"k_percent": k.tolist(), "control_share_honest": control_share(s_hon, t_te).tolist(),
           "control_share_leaky": control_share(s_leak, t_te).tolist(),
           "experiment_control_share": float(1 - t_te.mean()),
           "exposed_share_of_treated": float(te.exposure[te.treatment == 1].mean())}
    (ROOT / "results/leakage.json").write_text(json.dumps(res))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(k, np.array(res["control_share_honest"]) * 100, color="#1f5f8b", label="T-learner on pre-treatment features")
    ax.plot(k, np.array(res["control_share_leaky"]) * 100, color="#b23a48", label="Same model given `exposure`")
    ax.axhline(res["experiment_control_share"] * 100, color="#777", ls="--", lw=1, label="control share in the experiment")
    ax.set_xlabel("Budget: top % of users by the model's score")
    ax.set_ylabel("Control users in the targeted group (%)")
    ax.set_title("A post-treatment feature removes the control group from the top of the ranking", loc="left")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures/leakage.svg")
    for b in (5, 10, 20, 50):
        print(f"top {b}%: control share honest {res['control_share_honest'][b-1]:.3f}, "
              f"leaky {res['control_share_leaky'][b-1]:.3f}")


if __name__ == "__main__":
    main()
