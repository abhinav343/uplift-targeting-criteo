import numpy as np
import pandas as pd

from uplift.data import FEATURES, balance_table, split
from uplift.metrics import ate, bin_counts, bootstrap, curve_from_counts, qini_area
from uplift.models import SLearner, TLearner, TransformedOutcome


def synthetic(n=60_000, seed=0):
    """Randomised experiment where only users with f0 > 0 respond to treatment."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 12)).astype("float32")
    t = (rng.random(n) < 0.85).astype(int)
    base = 0.05 + 0.02 * (X[:, 1] > 0)
    lift = 0.06 * (X[:, 0] > 0)
    y = (rng.random(n) < base + t * lift).astype(int)
    return X, t, y, lift


def test_ate_recovers_known_effect():
    X, t, y, lift = synthetic()
    a = ate(t, y)
    assert a["lo"] < lift.mean() < a["hi"]


def test_oracle_policy_beats_random_and_curve_ends_at_ate():
    X, t, y, lift = synthetic()
    oracle = bin_counts(lift + 1e-9 * X[:, 2], t, y)
    rnd = bin_counts(np.random.default_rng(1).random(len(y)), t, y)
    co, cr = curve_from_counts(oracle), curve_from_counts(rnd)
    # treating everyone gives the same result whatever the ranking
    assert np.isclose(co["incremental_per_1000"][-1], cr["incremental_per_1000"][-1])
    assert np.isclose(co["uplift"][-1], ate(t, y)["ate"])
    # at a 50% budget the oracle captures (almost) all the effect, random about half
    assert co["incremental_per_1000"][49] > 1.6 * cr["incremental_per_1000"][49]
    assert qini_area(co) > qini_area(cr)


def test_bootstrap_interval_contains_point_estimate():
    X, t, y, lift = synthetic()
    c = bin_counts(lift, t, y)
    cv, bs = curve_from_counts(c), bootstrap(c, n_boot=200)
    i = 29
    assert bs["inc_lo"][i] <= cv["incremental_per_1000"][i] <= bs["inc_hi"][i]


def test_models_rank_responders_first():
    X, t, y, lift = synthetic(n=80_000)
    for M in (TLearner, SLearner, TransformedOutcome):
        s = M().fit(X, t, y).predict(X)
        assert s[lift > 0].mean() > s[lift == 0].mean(), M.name


def test_split_and_balance():
    X, t, y, _ = synthetic(n=20_000)
    df = pd.DataFrame(X, columns=FEATURES).assign(treatment=t, visit=y)
    tr, va, te = split(df)
    assert len(tr) + len(va) + len(te) == len(df)
    assert balance_table(te).smd.abs().max() < 0.1
