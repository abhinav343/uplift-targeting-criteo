"""Main experiment: balance check, ATE, uplift models, targeting curves with intervals.

    python scripts/run.py --data data/criteo-research-uplift-v2.1.csv.gz
Writes results/summary.json and results/curves.json (figures: scripts/figures.py).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uplift.data import FEATURES, balance_table, load, split  # noqa: E402
from uplift.metrics import ate, bin_counts, bootstrap, curve_from_counts, qini_area  # noqa: E402
from uplift.models import MODELS, Random  # noqa: E402

BUDGETS = [0.05, 0.10, 0.20, 0.30, 0.50, 1.00]


def evaluate(score, t, y, n_boot):
    counts = bin_counts(score, t, y)
    cv = curve_from_counts(counts)
    bs = bootstrap(counts, n_boot=n_boot)
    return counts, cv, bs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/criteo-research-uplift-v2.1.csv.gz"))
    ap.add_argument("--outcome", default="visit")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--train-frac", type=float, default=0.30)
    args = ap.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)

    t0 = time.time()
    df = load(args.data)
    n_rows, treated_share = len(df), float(df.treatment.mean())
    tr, va, te = split(df, train=args.train_frac)
    del df  # keep memory down: the three splits are all we need
    gc.collect()
    print(f"loaded {n_rows:,} rows; train {len(tr):,} valid {len(va):,} test {len(te):,} ({time.time()-t0:.0f}s)")
    summary = {"n_rows": n_rows, "n_train": len(tr), "n_valid": len(va), "n_test": len(te),
               "treated_share": treated_share, "outcome": args.outcome}

    # 1. randomisation check
    bal = balance_table(te)
    summary["balance_max_abs_smd"] = float(bal.smd.abs().max())
    summary["balance"] = bal.round(5).to_dict(orient="records")
    # 2. average effects on the test split
    summary["ate"] = {o: ate(te.treatment.values, te[o].values) for o in ["visit", "conversion"]}
    print("ATE visit", summary["ate"]["visit"])

    Xtr, ttr, ytr = tr[FEATURES].values, tr.treatment.values, tr[args.outcome].values
    Xva, tva, yva = va[FEATURES].values, va.treatment.values, va[args.outcome].values
    Xte, tte, yte = te[FEATURES].values, te.treatment.values, te[args.outcome].values

    # 3. fit, choose on validation, report everything on test
    scores_te, valid_qini, fit_s = {}, {}, {}
    for name, cls in MODELS.items():
        s = time.time()
        m = cls().fit(Xtr, ttr, ytr)
        fit_s[name] = time.time() - s
        valid_qini[name] = qini_area(curve_from_counts(bin_counts(m.predict(Xva), tva, yva)))
        scores_te[name] = m.predict(Xte)
        print(f"{name}: fit {fit_s[name]:.0f}s, valid qini {valid_qini[name]:.2f}")
    chosen = max(valid_qini, key=valid_qini.get)
    summary["valid_qini"], summary["fit_seconds"], summary["chosen_on_valid"] = valid_qini, fit_s, chosen
    scores_te["random"] = Random().predict(Xte)

    curves, draws = {}, {}
    for name, sc in scores_te.items():
        _, cv, bs = evaluate(sc, tte, yte, args.n_boot)
        draws[name] = bs.pop("inc_draws")
        curves[name] = {"k": cv["k"].tolist(), "uplift": cv["uplift"].tolist(),
                        "incremental_per_1000": cv["incremental_per_1000"].tolist(),
                        **{k: v.tolist() for k, v in bs.items()}, "qini": qini_area(cv)}

    # 4. results at fixed budgets, with paired differences against random targeting
    table = []
    for b in BUDGETS:
        i = int(round(b * 100)) - 1
        for name, c in curves.items():
            diff = draws[name][:, i] - draws["random"][:, i]
            table.append({"budget": b, "policy": name, "incremental_per_1000": c["incremental_per_1000"][i],
                          "lo": c["inc_lo"][i], "hi": c["inc_hi"][i], "uplift_in_group": c["uplift"][i],
                          "vs_random": float(np.mean(diff)), "vs_random_lo": float(np.percentile(diff, 2.5)),
                          "vs_random_hi": float(np.percentile(diff, 97.5))})
    summary["budget_table"] = table

    (ROOT / "results/curves.json").write_text(json.dumps(curves))
    (ROOT / "results/summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in ["chosen_on_valid", "valid_qini"]}, indent=2))
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
