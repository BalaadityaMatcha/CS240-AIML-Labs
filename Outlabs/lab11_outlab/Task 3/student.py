"""
Task 3 — Open-Ended Ensemble Fusion
=====================================
You have two baseline predictors from Tasks 1 and 2.
Combine them (and anything else you like) to get the lowest MAE on test data.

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
# Re-import your Task 1 and Task 2 systems.
# Adjust import paths to match your submission structure.
# ------------------------------------------------------------------
# from task1_student import GradientBoostingEnsemble, REGRESSION_LEARNERS
# from task2_student import KNORAURegressor, REGRESSION_MODELS


# ===========================================================================
# FUSION_LEARNERS — pool of weak learners available to your fusion
# ===========================================================================
# Rules:
#   • ≥ 5 unfitted estimators
#   • Only allowed base learners (same as Task 2)
#   • No pre-built boosting models

def _load_module(alias: str, rel_path: str):
    abs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), rel_path)
    spec = importlib.util.spec_from_file_location(alias, abs_path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_task1 = _load_module("task1_student", "../Task 1/student.py")
GradientBoostingEnsemble = _task1.GradientBoostingEnsemble
REGRESSION_LEARNERS      = _task1.REGRESSION_LEARNERS

ALLOWED_MODEL_SPECS = {
    DecisionTreeRegressor: {
        "max_depth": {1, 2, 3}
    },
    LinearRegression: {},
    Ridge: {
        "alpha": (1e-4, 1e3)
    },
    Lasso: {
        "alpha": (1e-4, 1e1)
    },
    KNeighborsRegressor: {
        "n_neighbors": {5, 10}
    },
    SVR: {
        "kernel": {"rbf"},
        "C": (0.1, 10.0),
        "epsilon": (0.01, 1.0),
    },
}

FUSION_LEARNERS: List[BaseEstimator] = [
    # TODO: add at least 5 weak learners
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
# task3_predict — entry point called by the autograder
# ===========================================================================

def task3_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test:  np.ndarray,
) -> np.ndarray:
    """
    Train your fusion strategy and return predictions for X_test.

    Parameters
    ----------
    X_train : (n_train, n_features)
    y_train : (n_train,)
    X_test  : (n_test,  n_features)

    Returns
    -------
    np.ndarray of shape (n_test,)

    Fusion ideas (pick one or invent your own)
    ------------------------------------------
    A) Simple weighted average of Task 1 and Task 2 predictions
         y_hat = w * y_task1 + (1 - w) * y_task2

    B) Learned weighted average — fit a Ridge on [y_task1, y_task2] using a
       validation split of the training data, then predict with it.

    C) Stacking — train a meta-learner on predictions from all FUSION_LEARNERS
       using cross-validation, then predict on test.

    D) Dynamic per-sample weighting — weight models based on local error
       estimates in the neighborhood of each test point.

    E) Anything else you can think of or find in the literature (or not in the literature ;) ).
    """
    # TODO: implement your fusion strategy here.
    n = len(X_train)
    oof_gb = np.zeros(n)
    for tr, val in KFold(n_splits=2, shuffle=True, random_state=0).split(X_train):
        gb = GradientBoostingEnsemble()
        gb.fit(REGRESSION_LEARNERS, X_train[tr], y_train[tr])
        oof_gb[val] = gb.predict(X_train[val])

    gb_full = GradientBoostingEnsemble()
    gb_full.fit(REGRESSION_LEARNERS, X_train, y_train)
    test_gb = gb_full.predict(X_test)

    oof_fusion = _oof_predictions(FUSION_LEARNERS, X_train, y_train, n_splits=3)

    gs = StandardScaler()
    X_tr_sc = gs.fit_transform(X_train)
    X_te_sc = gs.transform(X_test)
    fitted_fusion  = [clone(l).fit(X_tr_sc, y_train) for l in FUSION_LEARNERS]
    test_fusion    = np.column_stack([m.predict(X_te_sc) for m in fitted_fusion])

    meta_tr = np.hstack([oof_gb[:, None], oof_fusion])
    meta_te = np.hstack([test_gb[:, None], test_fusion])
    meta = Ridge(alpha=100.0)
    meta.fit(meta_tr, y_train)
    return meta.predict(meta_te)
    raise NotImplementedError
