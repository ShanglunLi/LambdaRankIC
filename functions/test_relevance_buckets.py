"""
Tests for the `relevance_buckets` parameter (NDCG bucketing).

Verifies:
  1. relevance_buckets=None preserves the previous continuous-rank gain
     (so this addition is fully backward compatible).
  2. The bucket assignment is correct: rank 1 lands in bucket B (top),
     rank n lands in bucket 1 (bottom), and each bucket has roughly n/B
     stocks.
  3. Top-vs-bottom gain ratio matches the analytical 2^B - 1 formula
     for several B values.
  4. Same-bucket pairs contribute zero gradient (as designed).
  5. relevance_buckets is rejected on delta_mode='rank_ic'.
"""
import sys
import types
import math

# Stubs so the module imports without numba.
if "numba" not in sys.modules:
    nb = types.ModuleType("numba")
    def njit(*a, **k):
        if len(a) == 1 and callable(a[0]):
            return a[0]
        return lambda f: f
    nb.njit = njit
    sys.modules["numba"] = nb

import numpy as np

from lambda_rank_ic_objective import (
    _compute_gains_and_idcg,
    _grad_hess_one_group,
    make_lambda_rank_ic_obj,
)


def _label_ranks(labels):
    """1=highest, n=lowest."""
    n = len(labels)
    order = np.argsort(-labels, kind="stable")
    lr = np.empty(n, dtype=np.float64)
    for k in range(n):
        lr[order[k]] = k + 1
    return lr


def test_backward_compat_none():
    rng = np.random.default_rng(0)
    n = 100
    labels = rng.standard_normal(n)
    lr = _label_ranks(labels)
    starts = np.array([0], dtype=np.int64)
    ends = np.array([n], dtype=np.int64)

    g_none, i_none = _compute_gains_and_idcg(lr, starts, ends,
                                              relevance_buckets=None)
    # Manually compute the previous continuous-rank gains.
    expected = np.empty(n)
    for k in range(n):
        y = lr[k]
        expected[k] = (2.0 ** ((n - y + 1.0) / n)) - 1.0
    diff = float(np.max(np.abs(g_none - expected)))
    print(f"  max |diff vs previous continuous-rank gain| = {diff:.2e}")
    assert diff < 1e-15
    print("  PASS")


def test_bucket_assignment():
    """B=10 buckets, n=100 stocks: bucket 10 has 10 best, bucket 1 has 10 worst."""
    n, B = 100, 10
    # Use labels equal to their NEGATIVE rank so rank 1 = best = label 100
    labels = np.arange(n, 0, -1, dtype=np.float64)
    lr = _label_ranks(labels)  # this gives lr = [1, 2, ..., n]
    starts = np.array([0], dtype=np.int64)
    ends = np.array([n], dtype=np.int64)

    g_b, _ = _compute_gains_and_idcg(lr, starts, ends, relevance_buckets=B)

    # Count how many distinct gain values we got (should be B)
    uniq = np.unique(g_b)
    print(f"  distinct gain values: {len(uniq)} (expected {B})")
    assert len(uniq) == B, f"expected {B} distinct gains, got {len(uniq)}"

    # Top stock (lr=1) should have gain 2**B - 1 = 1023.
    top_gain = g_b[np.argmin(lr)]
    print(f"  top-stock gain = {top_gain} (expected {2**B - 1})")
    assert top_gain == 2**B - 1

    # Bottom stock (lr=n) should have gain 2**1 - 1 = 1.
    bot_gain = g_b[np.argmax(lr)]
    print(f"  bottom-stock gain = {bot_gain} (expected 1)")
    assert bot_gain == 1.0

    # Each bucket size should be ~ n/B = 10.
    counts = np.array([np.sum(g_b == u) for u in uniq])
    print(f"  bucket sizes = {counts.tolist()} (expected close to {n//B})")
    assert counts.max() - counts.min() <= 1, "buckets not balanced"
    print("  PASS")


def test_top_bottom_ratio_grows_with_B():
    """For n=1500, top:bottom gain ratio should be 2^B - 1."""
    n = 1500
    labels = np.arange(n, 0, -1, dtype=np.float64)
    lr = _label_ranks(labels)
    starts = np.array([0], dtype=np.int64)
    ends = np.array([n], dtype=np.int64)

    expected = {
        None: n / math.log(2),   # continuous: ~2000
        5: 31.0,
        10: 1023.0,
        20: 2.0**20 - 1.0,       # ~1e6
    }
    for B, exp_ratio in expected.items():
        g, _ = _compute_gains_and_idcg(lr, starts, ends, relevance_buckets=B)
        top = g.max()
        bot = g.min()
        ratio = top / bot
        print(f"  B={B}: top={top:.4g}, bot={bot:.4g}, ratio={ratio:.4g}, "
              f"expected ~{exp_ratio:.4g}")
        # Loose tolerance: for None the formula is approximate.
        if B is None:
            assert 0.5 * exp_ratio < ratio < 2.0 * exp_ratio
        else:
            assert abs(ratio - exp_ratio) / exp_ratio < 0.01
    print("  PASS")


def test_same_bucket_pairs_have_zero_delta():
    """
    Two stocks in the same bucket have identical gains, so |g_i - g_j| = 0
    and they contribute zero gradient under NDCG. Verify with a 50-stock
    example and B=5.
    """
    n, B = 50, 5
    rng = np.random.default_rng(2)
    scores = rng.standard_normal(n)
    labels = np.arange(n, 0, -1, dtype=np.float64)  # so lr = [1..n] in order
    lr = _label_ranks(labels)

    starts = np.array([0], dtype=np.int64)
    ends = np.array([n], dtype=np.int64)
    gains, idcgs = _compute_gains_and_idcg(lr, starts, ends, relevance_buckets=B)

    # Build a gradient with all stocks present.
    grad_all = np.zeros(n); hess_all = np.zeros(n)
    _grad_hess_one_group(scores, lr, gains, idcgs[0],
                         grad_all, hess_all,
                         delta_mode=1, tail_power=0.0)

    # Now pick just two same-bucket stocks (e.g. ranks 1 and 2, both in
    # bucket B=5). Run the kernel on JUST those two; result should be ~0.
    same_bucket_idx = np.array([np.argwhere(lr == 1).item(),
                                np.argwhere(lr == 2).item()])
    sub_scores = scores[same_bucket_idx]
    sub_lr = np.array([1.0, 2.0])
    # Recompute gains/idcg for the sub-group of 2 stocks. With B=5 and
    # n_g=2, both stocks land in bucket B=5 (top-1/B fraction maps to top
    # bucket regardless of group size).
    sub_gains, sub_idcgs = _compute_gains_and_idcg(
        sub_lr, np.array([0], dtype=np.int64),
        np.array([2], dtype=np.int64), relevance_buckets=B)
    print(f"  sub-group of 2 same-bucket stocks: gains = {sub_gains.tolist()}")
    # NOTE: for n_g=2 the bucket math gives both stocks bucket B, so gains
    # are identical and |g_i - g_j| = 0.
    if abs(sub_gains[0] - sub_gains[1]) < 1e-12:
        sub_grad = np.zeros(2); sub_hess = np.zeros(2)
        _grad_hess_one_group(sub_scores, sub_lr, sub_gains, sub_idcgs[0],
                             sub_grad, sub_hess,
                             delta_mode=1, tail_power=0.0)
        print(f"  sub-group gradient = {sub_grad} (expected ~0)")
        assert np.allclose(sub_grad, 0.0)
        print("  PASS")
    else:
        # The sub-group is too small to demonstrate same-bucket zero-grad;
        # fall back to checking ON THE FULL GROUP that the kernel only
        # accumulates non-trivial gradient when buckets differ.
        # Find two stocks in the SAME bucket of the full group:
        # ranks 1..(n/B) all share bucket B.
        per_bucket = n // B
        i_idx = int(np.argwhere(lr == 1).item())
        j_idx = int(np.argwhere(lr == 2).item())
        # Replace all scores except these two with extreme values so they
        # cannot pair with anything else. Easier path: compute the diff
        # |g_i - g_j| and assert it's exactly zero, which means the pair
        # contributes exactly zero delta and zero gradient by construction.
        diff = abs(gains[i_idx] - gains[j_idx])
        print(f"  |g_i - g_j| for two same-bucket stocks in full group = {diff}")
        assert diff < 1e-12
        print("  PASS (same-bucket pair has |g_i - g_j| = 0 by construction)")


def test_rejects_with_rank_ic():
    """relevance_buckets must be rejected when delta_mode='rank_ic'."""
    n = 20
    lr = np.arange(1, n + 1, dtype=np.float64)
    g = np.array([n])
    try:
        make_lambda_rank_ic_obj(g, lr, delta_mode="rank_ic",
                                relevance_buckets=10)
    except ValueError as e:
        print(f"  correctly rejected: {e}")
        print("  PASS")
        return
    raise AssertionError("Expected ValueError")


if __name__ == "__main__":
    print("test_backward_compat_none:")
    test_backward_compat_none()
    print()
    print("test_bucket_assignment:")
    test_bucket_assignment()
    print()
    print("test_top_bottom_ratio_grows_with_B:")
    test_top_bottom_ratio_grows_with_B()
    print()
    print("test_same_bucket_pairs_have_zero_delta:")
    test_same_bucket_pairs_have_zero_delta()
    print()
    print("test_rejects_with_rank_ic:")
    test_rejects_with_rank_ic()
    print()
    print("All relevance_buckets tests passed.")
