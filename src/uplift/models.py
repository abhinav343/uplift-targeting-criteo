"""Uplift models: each scores a user by the estimated increase in outcome probability if treated.

All use scikit-learn's HistGradientBoosting so differences come from the uplift
formulation, not the learner.

* T-learner (two-model): separate outcome models for treated and control; uplift = p1(x) - p0(x).
* S-learner: one model with the treatment flag as a feature; uplift = p(x, 1) - p(x, 0).
* Transformed outcome: regress Z = Y (T - e) / (e (1 - e)), whose expectation given x equals the
  uplift when assignment probability e is known (it is: this is a randomised experiment).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor


def _clf(seed):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
                                          min_samples_leaf=500, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.1,
                                          n_iter_no_change=20, random_state=seed)


class Random:
    name = "random"

    def fit(self, X, t, y):
        return self

    def predict(self, X, seed: int = 0):
        return np.random.default_rng(seed).random(len(X))


class TLearner:
    name = "t_learner"

    def __init__(self, seed: int = 0):
        self.m1, self.m0 = _clf(seed), _clf(seed + 1)

    def fit(self, X, t, y):
        self.m1.fit(X[t == 1], y[t == 1])
        self.m0.fit(X[t == 0], y[t == 0])
        return self

    def predict(self, X):
        return self.m1.predict_proba(X)[:, 1] - self.m0.predict_proba(X)[:, 1]


class SLearner:
    name = "s_learner"

    def __init__(self, seed: int = 0):
        self.m = _clf(seed)

    def fit(self, X, t, y):
        self.m.fit(np.column_stack([X, t]), y)
        return self

    def predict(self, X):
        one, zero = np.ones(len(X)), np.zeros(len(X))
        return self.m.predict_proba(np.column_stack([X, one]))[:, 1] - \
            self.m.predict_proba(np.column_stack([X, zero]))[:, 1]


class TransformedOutcome:
    name = "transformed_outcome"

    def __init__(self, seed: int = 0):
        self.m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                               min_samples_leaf=2000, l2_regularization=1.0,
                                               early_stopping=True, validation_fraction=0.1,
                                               n_iter_no_change=20, random_state=seed)

    def fit(self, X, t, y):
        e = t.mean()  # known assignment probability in a randomised experiment
        z = y * (t - e) / (e * (1 - e))
        self.m.fit(X, z)
        return self

    def predict(self, X):
        return self.m.predict(X)


MODELS = {"t_learner": TLearner, "s_learner": SLearner, "transformed_outcome": TransformedOutcome}
