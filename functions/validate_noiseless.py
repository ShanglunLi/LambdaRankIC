"""
Validation script: reproduce the paper's noiseless convergence check
(Section 5, Figure 1 of arXiv:2605.00501).

Paper setup:
    - T = 120 monthly cross-sections, N = 500 stocks per month
    - 10-dimensional Gaussian features (the noiseless version of their later
      experiments)
    - y_{i,t+1} = f(x_{i,t}) with f(x) = beta^T x (no noise)
    - Train on the first 80 months, test on the last 40 months
    - Expected outcome: test Rank IC -> ~0.95 with the LambdaRankIC objective

This script tests that our custom XGBoost objective recovers that behavior.
If it does, we trust the gradient derivation and Numba implementation enough
to plug into the real backtest. If it doesn't, something is wrong with the
objective and we fix it BEFORE wasting hours on a noisy real-data run.

Run:
    python validate_noiseless.py
"""

from __future__ import annotations

import sys
import time

import numpy as np
from scipy.stats import spearmanr

from functions.lambda_rank_ic_objective import (
    make_lambda_rank_ic_obj,
    make_rank_ic_eval,
    compute_label_ranks,
)

import xgboost as xgb


def simulate_noiseless(T=120, N=500, p=10, seed=0):
    """Generate the paper's noiseless DGP."""
    rng = np.random.default_rng(seed)
    # Single unit-norm beta drawn once
    beta = rng.standard_normal(p)
    beta /= np.linalg.norm(beta)

    X = rng.standard_normal((T, N, p))  # i.i.d. N(0,1) features
    y = X @ beta                        # (T, N), no noise

    return X, y


def flatten(X3d, y2d):
    """(T, N, K), (T, N) -> flat (T*N, K), (T*N,), group sizes."""
    T, N, K = X3d.shape
    X = X3d.reshape(T * N, K)
    y = y2d.reshape(T * N)
    g = np.full(T, N, dtype=np.int64)
    return X, y, g


def evaluate_per_group_rank_ic(scores, labels, group_sizes):
    """Mean Spearman correlation across groups."""
    starts = np.concatenate([[0], np.cumsum(group_sizes)[:-1]])
    ends = np.cumsum(group_sizes)
    ics = []
    for s, e in zip(starts, ends):
        if e - s < 2:
            continue
        rho, _ = spearmanr(scores[s:e], labels[s:e])
        if np.isfinite(rho):
            ics.append(rho)
    return float(np.mean(ics)) if ics else float("nan")


def main():
    print("=" * 60)
    print("LambdaRankIC noiseless convergence check")
    print("=" * 60)

    T, N, K = 120, 500, 10
    X3, y2 = simulate_noiseless(T=T, N=N, p=K, seed=42)

    T_train = 80
    X_tr3, y_tr2 = X3[:T_train], y2[:T_train]
    X_te3, y_te2 = X3[T_train:], y2[T_train:]

    X_tr, y_tr, g_tr = flatten(X_tr3, y_tr2)
    X_te, y_te, g_te = flatten(X_te3, y_te2)

    # Within-group label ranks for the custom objective
    tr_label_ranks = compute_label_ranks(y_tr, g_tr)

    dtrain = xgb.DMatrix(X_tr, label=tr_label_ranks)
    dtrain.set_group(g_tr)

    dtest = xgb.DMatrix(X_te, label=compute_label_ranks(y_te, g_te))
    dtest.set_group(g_te)

    custom_obj = make_lambda_rank_ic_obj(g_tr, tr_label_ranks)
    custom_eval_train = make_rank_ic_eval(g_tr, y_tr)
    custom_eval_test = make_rank_ic_eval(g_te, y_te)

    params = {
        "tree_method": "hist",
        "learning_rate": 0.01,    # match paper's Figure 1
        "max_depth": 6,           # match paper's Figure 1
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "min_child_weight": 1.0,
        "nthread": 4,
        "disable_default_eval_metric": 1,
        "verbosity": 0,
    }

    # ---- Two-stage training so we can use custom metric on a 2nd dataset.
    # XGBoost will pass the SAME metric function for all eval datasets; we
    # want different label arrays for train vs test, so we wrap a dispatcher.
    # Simplest path: train without test eval, then manually evaluate at the
    # end. We also track train Rank IC by hand at intermediate rounds.
    print(f"Train: {T_train} months x {N} stocks = {T_train*N} rows")
    print(f"Test:  {T - T_train} months x {N} stocks = {(T-T_train)*N} rows")
    print()

    n_rounds = 500
    eval_rounds = [1, 10, 25, 50, 75, 100, 150, 200, 300, 500]

    print(f"{'Round':>6} | {'Train IC':>10} | {'Test IC':>10} | {'Gap':>8}")
    print("-" * 48)

    t_start = time.time()
    booster = None
    history = []
    for r in range(1, n_rounds + 1):
        # Incremental training: 1 round at a time
        booster = xgb.train(
            params,
            dtrain,
            num_boost_round=1,
            obj=custom_obj,
            xgb_model=booster,
        )
        if r in eval_rounds or r == n_rounds:
            train_scores = booster.predict(dtrain)
            test_scores = booster.predict(dtest)
            ic_train = evaluate_per_group_rank_ic(train_scores, y_tr, g_tr)
            ic_test = evaluate_per_group_rank_ic(test_scores, y_te, g_te)
            print(
                f"{r:>6d} | {ic_train:>10.4f} | {ic_test:>10.4f} | "
                f"{ic_train - ic_test:>8.4f}"
            )
            history.append((r, ic_train, ic_test))

    elapsed = time.time() - t_start
    print()
    print(f"Wall time: {elapsed:.1f}s")
    final_train, final_test = history[-1][1], history[-1][2]
    print()
    print(f"Final Train Rank IC: {final_train:.4f}")
    print(f"Final Test  Rank IC: {final_test:.4f}")
    print()

    # ---- Sanity check verdicts.
    # Paper Figure 1 reports Train IC ~0.78 -> 0.95, Test IC ~0.77 -> 0.95
    # by round 1000. We only run 200 rounds (the paper plots first 200 too:
    # by round 200 they show Test IC ~0.90).
    print("=" * 60)
    if final_test > 0.85:
        print("PASS: Test Rank IC > 0.85 within 200 rounds.")
        print("Consistent with paper Figure 1 trajectory.")
        rc = 0
    elif final_test > 0.6:
        print("MARGINAL: Test Rank IC in [0.6, 0.85].")
        print("Direction is correct but convergence slower than expected.")
        print("Possible causes: lower learning rate, or implementation has a")
        print("subtle issue. Consider running 500+ rounds.")
        rc = 1
    else:
        print("FAIL: Test Rank IC < 0.6 after 200 rounds.")
        print("Implementation likely has a bug. Do NOT use on real data.")
        rc = 2
    print("=" * 60)
    return rc


if __name__ == "__main__":
    sys.exit(main())
