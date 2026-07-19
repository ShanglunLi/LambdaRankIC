"""
Test the make_rank_ic_eval_dispatch routing logic.
Does NOT require xgboost or numba.
"""
import numpy as np
from scipy.stats import spearmanr

from functions.lambda_rank_ic_objective import (
    make_rank_ic_eval_dispatch,
    make_rank_ic_eval,
)


def test_dispatch_routes_correctly():
    rng = np.random.default_rng(0)

    # Dataset A: 3 groups of 5 rows = 15 rows
    g_a = np.array([5, 5, 5])
    y_a = rng.standard_normal(15)
    preds_a = rng.standard_normal(15)

    # Dataset B: 2 groups of 7 rows = 14 rows  (different total length)
    g_b = np.array([7, 7])
    y_b = rng.standard_normal(14)
    preds_b = rng.standard_normal(14)

    dispatch = make_rank_ic_eval_dispatch([(g_a, y_a), (g_b, y_b)])

    # When called with 15-row predictions, should route to dataset A.
    name_a, val_a = dispatch(preds_a, None)
    expected_a = np.mean([
        spearmanr(preds_a[0:5], y_a[0:5])[0],
        spearmanr(preds_a[5:10], y_a[5:10])[0],
        spearmanr(preds_a[10:15], y_a[10:15])[0],
    ])
    assert name_a == "mean_rank_ic"
    assert abs(val_a - expected_a) < 1e-12, (val_a, expected_a)
    print(f"  dataset A: dispatch returned {val_a:.6f}, expected {expected_a:.6f}  OK")

    # When called with 14-row predictions, should route to dataset B.
    name_b, val_b = dispatch(preds_b, None)
    expected_b = np.mean([
        spearmanr(preds_b[0:7], y_b[0:7])[0],
        spearmanr(preds_b[7:14], y_b[7:14])[0],
    ])
    assert name_b == "mean_rank_ic"
    assert abs(val_b - expected_b) < 1e-12, (val_b, expected_b)
    print(f"  dataset B: dispatch returned {val_b:.6f}, expected {expected_b:.6f}  OK")

    # Mismatched length should raise.
    try:
        dispatch(rng.standard_normal(20), None)
    except ValueError as e:
        print(f"  unknown length: correctly raised ValueError: {e}")
    else:
        raise AssertionError("Expected ValueError for unknown length")

    # Ambiguous datasets (same length) should raise at construction time.
    try:
        make_rank_ic_eval_dispatch([
            (np.array([5, 5, 5]), rng.standard_normal(15)),
            (np.array([5, 10]),   rng.standard_normal(15)),
        ])
    except ValueError as e:
        print(f"  duplicate length: correctly raised ValueError: {e}")
    else:
        raise AssertionError("Expected ValueError for duplicate dataset lengths")


def test_dispatch_matches_single():
    """The dispatch version with one dataset should match the single version."""
    rng = np.random.default_rng(1)
    g = np.array([10, 12, 8, 15])
    y = rng.standard_normal(g.sum())
    preds = rng.standard_normal(g.sum())

    single = make_rank_ic_eval(g, y)
    dispatch = make_rank_ic_eval_dispatch([(g, y)])

    _, v_single = single(preds, None)
    _, v_dispatch = dispatch(preds, None)
    assert abs(v_single - v_dispatch) < 1e-12, (v_single, v_dispatch)
    print(f"  single ({v_single:.6f}) == dispatch ({v_dispatch:.6f})  OK")


if __name__ == "__main__":
    print("test_dispatch_routes_correctly:")
    test_dispatch_routes_correctly()
    print()
    print("test_dispatch_matches_single:")
    test_dispatch_matches_single()
    print()
    print("All dispatch tests passed.")
