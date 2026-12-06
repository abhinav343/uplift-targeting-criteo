# Who benefits from ad targeting? Uplift modelling on a 14-million-user experiment

**Live demo:** [huggingface.co/spaces/Stephen343/uplift-targeting-criteo](https://huggingface.co/spaces/Stephen343/uplift-targeting-criteo) (runs in the browser and reads the stored results in this repository).

Criteo ran a randomised experiment: 85% of users were eligible for ad targeting, 15% were held out. This project asks
a budget question: **if you can only target a fraction of users, whom should you pick, and how many extra visits does
that buy compared with picking at random?**

The models rank users by their estimated *uplift*, meaning how much targeting changes their chance of visiting the site. A
user who would visit anyway, or never, gains nothing from an ad. Everything is evaluated on 9.1 million held-out users
whose treatment was randomised, so the comparison within each targeted group is a real experiment, not a model's opinion.

![Incremental visits at each budget](figures/targeting_curve.svg)

## Main results (held-out test set, 9,085,970 users)

| | |
|---|---|
| Average effect of targeting on visit rate | **+1.02 pp** (3.84% → 4.86%; 95% CI 0.98 to 1.06) |
| Average effect on conversion rate | +0.12 pp (0.19% → 0.31%) |
| Extra visits per 1,000 users if everyone is targeted | 10.2 |
| Extra visits per 1,000 users, targeting the top 20% by the transformed-outcome model | **7.8** (95% CI 7.5 to 8.1) |
| Same 20% budget, random targeting | 2.1 |

At a fifth of the budget the model-ranked policy gets about **three quarters of the visits that targeting everyone
would**. The effect is highly concentrated: the top decile's uplift is about 6 percentage points, six times the
average, while the bottom four deciles are close to zero.

![Uplift by decile](figures/uplift_by_decile.svg)

### Policies at fixed budgets (extra visits per 1,000 users, 95% bootstrap intervals)

| Budget | Two-model (T-learner) | Single model (S-learner) | Transformed outcome | Random |
|---|---|---|---|---|
| 5% | 4.3 [4.1, 4.5] | 4.6 [4.4, 4.7] | 4.4 [4.2, 4.6] | 0.5 |
| 10% | 5.8 [5.6, 6.0] | 5.8 [5.6, 6.1] | 6.1 [5.9, 6.3] | 1.1 |
| 20% | 7.7 [7.4, 7.9] | 7.5 [7.3, 7.8] | 7.8 [7.5, 8.1] | 2.1 |
| 30% | 8.6 [8.3, 8.9] | 8.6 [8.3, 8.9] | 8.7 [8.4, 9.0] | 3.1 |
| 50% | 9.3 [9.0, 9.6] | 9.6 [9.3, 9.9] | 9.7 [9.4, 10.0] | 5.2 |
| 100% | 10.2 | 10.2 | 10.2 | 10.2 |

All three formulations beat random targeting by a wide margin at every budget below 100%. The paired bootstrap difference
from random is positive with intervals far from zero, for example +5.7 [5.4, 6.0] per 1,000 for the transformed outcome at 20%.
**Between the three models the differences are small and mostly within the intervals.** The transformed-outcome model was
chosen beforehand on the validation split (Qini area 3.91 vs 3.80 and 3.72). It is also the cheapest to fit (13 s against
45 s and 607 s on 2 CPU cores).

## A check that changed the story: the randomisation is not perfect

If assignment were purely random, a ranking built from pre-treatment features would leave the control share unchanged in every
slice (about 15%). It does not. The honest T-learner's top 5% contains only 12.6% control users. Two more checks:

* **Balance.** Standardised mean differences between arms are all below 0.05, the kind of value a balance table would
  call "fine" (figure below).
* **Propensity model.** A gradient-boosted classifier predicts treatment from the features with **test AUC
  0.510 ± 0.0005**. That is small, but with 9 million users it is clearly not zero.

The imbalance matters because the same features predict visits. Re-estimating every number with inverse-propensity weights
(Hajek estimator, `scripts/propensity_check.py`) gives:

| | Unweighted | Propensity-weighted |
|---|---|---|
| Average effect on visit rate | 1.02 pp | 0.73 pp |
| Transformed outcome, top 20%: extra visits per 1,000 | 7.8 | 6.5 |
| Share of the total effect captured by the top 20% | 76% | 89% |
| Transformed outcome, top 50%: extra visits per 1,000 | 9.6 | 7.0 |

(The unweighted column is recomputed by the same script with a plain sort, so it can differ from the main table by up to 0.1
through tie-breaking.)

**Conclusion.** The ranking and the "target the top 20–30%" decision hold up under both estimates. The absolute size of the
effect does not: it is uncertain by roughly a third, depending on whether you trust the raw randomisation or the propensity
adjustment. A careful report quotes both.

![Balance](figures/balance.svg)

## A mistake to avoid: post-treatment features

The dataset includes `exposure`, which records whether the user actually saw an ad. It is tempting as a feature because it predicts
visits strongly. However, it is only known after treatment and can only be 1 for treated users (3.6% of them). A model
given it ranks exposed users first, which strips control users out of the top of the ranking: the top 2% contains
no control users at all, and the top 5% has 6.7% (against 12.6% for the honest model). A model like that cannot be used before deciding whom to target, and its apparent
performance is not measurable on a randomised comparison. `scripts/leakage.py` reproduces this.

![Leakage](figures/leakage.svg)

## Decision memo

* **Population**: users in the Criteo experiment (anonymised features f0–f11; the experiment covered 13,979,592 users).
* **Outcome**: site visit. Conversion is too rare (0.3%) for stable ranking at this sample size, so it is reported only as an
  average effect.
* **Recommendation**: rank by the transformed-outcome model and target the top 20–30%. Beyond 30% each extra percentage
  point of budget buys less than half the average effect. Where the cut-off falls depends on what an ad costs and what
  a visit is worth; `app.py` computes the net value for any choice.
* **Assumptions**: the experiment's assignment is close enough to random within ranked segments (see the propensity check:
  the ranking survives, absolute numbers move by about 30%); the users and the ad product stay similar to those in the
  experiment; no interference between users.

## How it works

```
src/uplift/data.py      load + cache to Parquet, random split (30% train / 5% validation / 65% test), balance table
src/uplift/models.py    T-learner, S-learner, transformed outcome (all HistGradientBoosting), random baseline
src/uplift/metrics.py   targeting curves, Qini area, ATE; bootstrap over 50 random folds for intervals
scripts/run.py          the main experiment -> results/summary.json, results/curves.json
scripts/propensity_check.py   propensity AUC and inverse-propensity re-estimates
scripts/leakage.py      the post-treatment feature demonstration
scripts/figures.py      figures in figures/
app.py                  Gradio budget explorer (reads results/, no data download needed)
```

The test split is deliberately large (65%). Uplift is a small difference between two small rates, so sampling error, not
model capacity, is the bottleneck. The models are chosen on the validation split only.

## Reproduce

```bash
pip install -e ".[dev,app]"
mkdir -p data && curl -L -o data/criteo-research-uplift-v2.1.csv.gz \
  https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz   # 311 MB
python scripts/run.py               # ~15 min on 2 CPU cores, ~5 GB RAM
python scripts/propensity_check.py  # ~15 min
python scripts/leakage.py
python scripts/figures.py
pytest                              # synthetic-data tests: known effect recovered, oracle beats random, intervals cover
python app.py                       # interactive budget explorer
```

## Limitations

* Features are anonymised, so the model cannot be explained in business terms. The deciles show *where* the effect is,
  not *why*.
* One experiment, one outcome window. A policy learned here is evaluated on the same experiment's held-out users, not on a
  future campaign.
* Bootstrap intervals resample users. They do not include model-refitting variance (refitting the models on resampled
  training data would widen them a little).

## Data and licence

Criteo Uplift Prediction Dataset v2.1 (Diemert et al., *A Large Scale Benchmark for Uplift Modeling*, 2018), CC BY-NC-SA 4.0,
via the [Hugging Face mirror](https://huggingface.co/datasets/criteo/criteo-uplift). Code in this repository: MIT.
