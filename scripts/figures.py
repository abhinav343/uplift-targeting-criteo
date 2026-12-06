"""Make the README figures from results/curves.json and results/summary.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
C = json.loads((ROOT / "results/curves.json").read_text())
S = json.loads((ROOT / "results/summary.json").read_text())
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
LABEL = {"t_learner": "Two-model (T-learner)", "s_learner": "Single model (S-learner)",
         "transformed_outcome": "Transformed outcome", "random": "Random targeting"}
COLOR = {"t_learner": "#1f5f8b", "s_learner": "#c8742f", "transformed_outcome": "#4c8c4a", "random": "#777777",
         "leaky_t_learner_with_exposure": "#b23a48"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
                     "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                     "svg.hashsalt": "uplift"})  # deterministic SVG ids

# 1. targeting curve
fig, ax = plt.subplots(figsize=(7, 4.3))
for name in ["t_learner", "s_learner", "transformed_outcome", "random"]:
    c = C[name]
    s = slice(1, None, 2)  # every 2% of budget keeps the figure light; the curves are smooth at this scale
    k = np.array(c["k"])[s] * 100
    ax.plot(k, np.array(c["incremental_per_1000"])[s], color=COLOR[name], label=LABEL[name],
            lw=2 if name != "random" else 1.5, ls="-" if name != "random" else "--")
    ax.fill_between(k, np.array(c["inc_lo"])[s], np.array(c["inc_hi"])[s], color=COLOR[name], alpha=0.15, lw=0)
ax.set_xlabel("Budget: share of users targeted, ranked by the policy (%)")
ax.set_ylabel("Extra visits per 1,000 users")
ax.set_title("Incremental visits at each budget (test set, 95% intervals)", loc="left")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "targeting_curve.svg")

# 2. uplift inside each decile of the chosen model's ranking
best = S["chosen_on_valid"]
c = C[best]
k = np.array(c["k"])
inc = np.array(c["incremental_per_1000"]) / 1000
dec = [(inc[i] - (inc[i - 10] if i >= 10 else 0)) / 0.10 for i in range(9, 100, 10)]
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(range(1, 11), np.array(dec) * 100, color=COLOR[best])
ax.axhline(S["ate"]["visit"]["ate"] * 100, color="k", ls="--", lw=1, label="average effect (all users)")
ax.set_xticks(range(1, 11))
ax.set_xlabel(f"Decile of predicted uplift ({LABEL[best]}; 1 = highest)")
ax.set_ylabel("Visit-rate uplift in decile (pp)")
ax.set_title("Where the effect is concentrated", loc="left")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "uplift_by_decile.svg")

# 3. leakage (data from scripts/leakage.py)
L = json.loads((ROOT / "results/leakage.json").read_text())
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(L["k_percent"], np.array(L["control_share_honest"]) * 100, color="#1f5f8b", label="T-learner on pre-treatment features")
ax.plot(L["k_percent"], np.array(L["control_share_leaky"]) * 100, color="#b23a48", label="Same model given `exposure`")
ax.axhline(L["experiment_control_share"] * 100, color="#777", ls="--", lw=1, label="control share in the experiment")
ax.set_xlabel("Budget: top % of users by the model's score")
ax.set_ylabel("Control users in the targeted group (%)")
ax.set_title("A post-treatment feature empties the top of the ranking of control users", loc="left")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "leakage.svg")

# 4. balance
bal = S["balance"]
fig, ax = plt.subplots(figsize=(7, 2.8))
ax.bar([b["feature"] for b in bal], [b["smd"] for b in bal], color="#1f5f8b")
ax.axhline(0.1, color="#b23a48", ls=":", lw=1)
ax.axhline(-0.1, color="#b23a48", ls=":", lw=1)
ax.set_ylim(-0.12, 0.12)
ax.set_ylabel("Std. mean difference")
ax.set_title("Treated vs control on pre-treatment features (test set): balanced", loc="left")
fig.tight_layout()
fig.savefig(OUT / "balance.svg")
print("figures written to", OUT)
