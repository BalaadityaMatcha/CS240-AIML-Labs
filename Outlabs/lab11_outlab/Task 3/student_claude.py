"""
Task 3 — Open-Ended Ensemble Fusion
=====================================
Beat the baselines from Tasks 1 and 2.

Rules
-----
* Edit THIS file only. Do not rename task3_predict or FUSION_LEARNERS.
* No pre-built boosting libraries (XGBoost, LightGBM, GradientBoostingRegressor, …).
* Allowed base learners: same weak-learner constraint as Task 2.
* Do NOT use test labels at any point.
"""

import os
import importlib.util
import numpy as np
from typing import List
from sklearn.base import BaseEstimator, clone
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold


# ------------------------------------------------------------------
# Import Task 1 system (GradientBoosting as an additional signal)
# ------------------------------------------------------------------
def _load_module(alias: str, rel_path: str):
    abs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), rel_path)
    spec = importlib.util.spec_from_file_location(alias, abs_path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_task1 = _load_module("task1_student", "../Task 1/student.py")
GradientBoostingEnsemble = _task1.GradientBoostingEnsemble
REGRESSION_LEARNERS      = _task1.REGRESSION_LEARNERS


# ===========================================================================
# FUSION_LEARNERS — pool of weak learners available to your fusion
# ===========================================================================

ALLOWED_MODEL_SPECS = {
    DecisionTreeRegressor: {"max_depth": {1, 2, 3}},
    LinearRegression:      {},
    Ridge:                 {"alpha": (1e-4, 1e3)},
    Lasso:                 {"alpha": (1e-4, 1e1)},
    KNeighborsRegressor:   {"n_neighbors": {5, 10}},
    SVR:                   {"kernel": {"rbf"}, "C": (0.1, 10.0), "epsilon": (0.01, 1.0)},
}

FUSION_LEARNERS: List[BaseEstimator] = [
    SVR(kernel="rbf", C=10.0, epsilon=0.01),
    KNeighborsRegressor(n_neighbors=5,  weights="distance"),
    KNeighborsRegressor(n_neighbors=10, weights="distance"),
    KNeighborsRegressor(n_neighbors=5),
    KNeighborsRegressor(n_neighbors=10),
    Ridge(alpha=10.0),
    DecisionTreeRegressor(max_depth=3),
    LinearRegression(),
    Lasso(alpha=0.1),
    DecisionTreeRegressor(max_depth=2),
]


def _oof_predictions(learners, X, y, n_splits=3, random_state=42):
    """
    Leakage-free OOF predictions. StandardScaler fitted inside each fold.
    Returns ndarray of shape (n_samples, n_learners).
    """
    n, n_l = X.shape[0], len(learners)
    oof = np.zeros((n, n_l))
    for tr, val in KFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(X):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr]); Xval = sc.transform(X[val])
        for j, lrn in enumerate(learners):
            m = clone(lrn); m.fit(Xtr, y[tr])
            oof[val, j] = m.predict(Xval)
    return oof


# ===========================================================================
# task3_predict
# ===========================================================================

def task3_predict(X_train, y_train, X_test):
    """
    3-level stacking:
      Signal A — Task 1 GradientBoosting OOF (boosting signal, orthogonal to stacking)
      Signal B — FUSION_LEARNERS OOF with SVR (stacking signal)
      Meta     — Ridge(alpha=100) on [A | B], no raw X (reduces overfitting)
    """
    n = len(X_train)

    # ------------------------------------------------------------------
    # Signal A: Task 1 GradientBoosting — 2-fold OOF + full fit
    # Fast: REGRESSION_LEARNERS now uses Lasso instead of SVR.
    # ------------------------------------------------------------------
    oof_gb = np.zeros(n)
    for tr, val in KFold(n_splits=2, shuffle=True, random_state=0).split(X_train):
        gb = GradientBoostingEnsemble()
        gb.fit(REGRESSION_LEARNERS, X_train[tr], y_train[tr])
        oof_gb[val] = gb.predict(X_train[val])

    gb_full = GradientBoostingEnsemble()
    gb_full.fit(REGRESSION_LEARNERS, X_train, y_train)
    test_gb = gb_full.predict(X_test)

    # ------------------------------------------------------------------
    # Signal B: FUSION_LEARNERS — 3-fold OOF (more stable than 2-fold
    # especially for SVR which needs enough training data per fold)
    # ------------------------------------------------------------------
    oof_fusion = _oof_predictions(FUSION_LEARNERS, X_train, y_train, n_splits=3)

    gs = StandardScaler()
    X_tr_sc = gs.fit_transform(X_train)
    X_te_sc = gs.transform(X_test)
    fitted_fusion  = [clone(l).fit(X_tr_sc, y_train) for l in FUSION_LEARNERS]
    test_fusion    = np.column_stack([m.predict(X_te_sc) for m in fitted_fusion])

    # ------------------------------------------------------------------
    # Meta: Ridge on OOF signals only — no raw X (controls overfitting)
    # ------------------------------------------------------------------
    meta_tr = np.hstack([oof_gb[:, None], oof_fusion])
    meta_te = np.hstack([test_gb[:, None], test_fusion])

    meta = Ridge(alpha=100.0)
    meta.fit(meta_tr, y_train)
    return meta.predict(meta_te)
