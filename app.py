"""Interactive budget explorer for the uplift results (reads precomputed results, no data download).

    pip install -e ".[app]" && python app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
C = json.loads((ROOT / "results/curves.json").read_text())
S = json.loads((ROOT / "results/summary.json").read_text())
POLICIES = {"Two-model (T-learner)": "t_learner", "Single model (S-learner)": "s_learner",
            "Transformed outcome": "transformed_outcome"}


def explore(budget_pct, policy_label, users, cost_per_user, value_per_visit):
    p = POLICIES[policy_label]
    i = int(budget_pct) - 1
    c, r = C[p], C["random"]
    inc, lo, hi = c["incremental_per_1000"][i], c["inc_lo"][i], c["inc_hi"][i]
    rinc = r["incremental_per_1000"][i]
    targeted = users * budget_pct / 100
    extra = inc * users / 1000
    profit = extra * value_per_visit - targeted * cost_per_user
    text = (f"### Target the top {budget_pct}% ({targeted:,.0f} users)\n"
            f"- Extra visits: **{extra:,.0f}** (95% interval {lo * users / 1000:,.0f} to {hi * users / 1000:,.0f})\n"
            f"- Random targeting at the same budget: {rinc * users / 1000:,.0f}\n"
            f"- Visit-rate uplift among targeted users: {c['uplift'][i] * 100:.2f} percentage points\n"
            f"- Net value with your cost and value assumptions: **{profit:,.0f}**")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    k = np.array(c["k"]) * 100
    ax.plot(k, c["incremental_per_1000"], label=policy_label, color="#1f5f8b")
    ax.fill_between(k, c["inc_lo"], c["inc_hi"], alpha=0.2, color="#1f5f8b")
    ax.plot(k, r["incremental_per_1000"], "--", color="#777", label="Random targeting")
    ax.axvline(budget_pct, color="#b23a48", lw=1)
    ax.set_xlabel("Budget (%)")
    ax.set_ylabel("Extra visits per 1,000 users")
    ax.legend(frameon=False)
    fig.tight_layout()
    return text, fig


with gr.Blocks(title="Uplift targeting explorer") as demo:
    gr.Markdown("# Who benefits from ad targeting?\nCriteo randomised experiment "
                f"({S['n_rows']:,} users). Pick a budget and see how many extra visits each ranking delivers on "
                "held-out users, with bootstrap intervals.")
    with gr.Row():
        b = gr.Slider(1, 100, value=20, step=1, label="Budget: % of users targeted")
        p = gr.Dropdown(list(POLICIES), value="Two-model (T-learner)", label="Ranking")
    with gr.Row():
        u = gr.Number(1_000_000, label="Eligible users")
        cpu = gr.Number(0.001, label="Cost per targeted user")
        vpv = gr.Number(0.5, label="Value per extra visit")
    out, plot = gr.Markdown(), gr.Plot()
    for w in (b, p, u, cpu, vpv):
        w.change(explore, [b, p, u, cpu, vpv], [out, plot])
    demo.load(explore, [b, p, u, cpu, vpv], [out, plot])

if __name__ == "__main__":
    demo.launch()
