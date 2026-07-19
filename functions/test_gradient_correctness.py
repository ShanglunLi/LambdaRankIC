"""
Gradient correctness check via finite differences.

We test that the analytic gradient and Hessian from the paper's Algorithm 1
agrees with numerical differentiation of the LambdaRankIC LOSS defined in
Eq. (20) of the paper:

    l_C(y, s) = sum_{y_i > y_j} [ Delta_RankIC_ij * log2(1 + exp(-(s_i - s_j))) ]

where Delta_RankIC_ij is the (always non-negative) scaling factor and the
sum is over unordered pairs where stock i has a HIGHER true return.

If our implementation is correct, then for a random score vector s and
random labels y on a small group, the analytic grad we compute should
match (loss(s + eps*e_i) - loss(s - eps*e_i)) / (2*eps) to within ~1e-5.

This script does NOT require xgboost or numba.
"""

import numpy as np
import math


def loss_lambdaranic(scores, label_ranks, predicted_ranks):
    """
    Compute the LambdaRankIC LOSS l_C from Eq. (20).
    Sum over pairs (i, j) where label_ranks[i] < label_ranks[j], i.e.,
    i has a higher true return (rank 1 = highest return).
    """
    n = len(scores)
    denom = n * (n * n - 1)
    L = 0.0
    for i in range(n):
        for j in range(n):
            if label_ranks[i] < label_ranks[j]:
                # i should rank above j: i is the "winner"
                delta = 12.0 * abs(predicted_ranks[j] - predicted_ranks[i]) * \
                        abs(label_ranks[i] - label_ranks[j]) / denom
                # log2(1 + exp(-(s_i - s_j))) = log(1+e^-z) / log(2)
                z = scores[i] - scores[j]
                L += delta * math.log1p(math.exp(-z)) / math.log(2.0)
    return L


def analytic_grad_hess(scores, label_ranks, predicted_ranks):
    """
    Exact replica of the inner kernel _grad_hess_one_group in
    lambda_rank_ic_objective.py, written in pure Python for testing.

    Note: the implementation uses NATURAL log (in the sigmoid form),
    not log2. The factor of 1/log(2) from log2 vs ln just rescales the
    loss by a constant and changes the gradient/Hessian by the same
    constant. We'll account for this in the FD test by comparing scaled
    quantities.
    """
    n = len(scores)
    denom = n * (n * n - 1)
    grad = np.zeros(n)
    hess = np.zeros(n)
    for ii in range(n):
        for jj in range(ii + 1, n):
            i, j = ii, jj
            yi, yj = label_ranks[i], label_ranks[j]
            if yi == yj:
                continue
            if yi > yj:
                i, j = j, i
                yi, yj = yj, yi
            ri = predicted_ranks[i]
            rj = predicted_ranks[j]
            delta = 12.0 * abs(rj - ri) * abs(yi - yj) / denom
            diff = scores[i] - scores[j]
            # numerically stable sigmoid
            if diff >= 0:
                p = 1.0 / (1.0 + math.exp(-diff))
            else:
                e = math.exp(diff)
                p = e / (1.0 + e)
            lam_ij = (p - 1.0) * delta
            h_ij = 2.0 * p * (1.0 - p) * delta
            grad[i] += lam_ij
            grad[j] -= lam_ij
            hess[i] += h_ij
            hess[j] += h_ij
    return grad, hess


def loss_natural_log(scores, label_ranks, predicted_ranks):
    """Same as loss_lambdaranic but in natural log (matches the algorithm)."""
    n = len(scores)
    denom = n * (n * n - 1)
    L = 0.0
    for i in range(n):
        for j in range(n):
            if label_ranks[i] < label_ranks[j]:
                delta = 12.0 * abs(predicted_ranks[j] - predicted_ranks[i]) * \
                        abs(label_ranks[i] - label_ranks[j]) / denom
                z = scores[i] - scores[j]
                if z >= 0:
                    L += delta * math.log1p(math.exp(-z))
                else:
                    L += delta * (-z + math.log1p(math.exp(z)))
    return L


def run_check(seed=0, n=8, eps=1e-5):
    rng = np.random.default_rng(seed)
    scores = rng.standard_normal(n)
    labels = rng.standard_normal(n)
    # Compute label ranks (1 = highest label)
    order_lab = np.argsort(-labels, kind="stable")
    label_ranks = np.empty(n)
    for k in range(n):
        label_ranks[order_lab[k]] = k + 1

    # Predicted ranks from current scores
    order_score = np.argsort(-scores, kind="stable")
    predicted_ranks = np.empty(n)
    for k in range(n):
        predicted_ranks[order_score[k]] = k + 1

    # Analytic gradient
    grad_an, hess_an = analytic_grad_hess(scores, label_ranks, predicted_ranks)

    # Finite-difference gradient: IMPORTANT — when we perturb a single
    # score s_i, the PREDICTED RANKS can change discontinuously. The paper's
    # algorithm treats predicted ranks as FIXED when computing the gradient
    # of the loss with respect to scores (this is the "lambda" trick: it's
    # a pseudo-gradient, not a true gradient of l_C). So we compare against
    # FD of the loss WITH FROZEN PREDICTED RANKS — i.e., the conditional
    # gradient that the algorithm actually computes.
    grad_fd = np.zeros(n)
    for i in range(n):
        s_plus = scores.copy(); s_plus[i] += eps
        s_minus = scores.copy(); s_minus[i] -= eps
        Lp = loss_natural_log(s_plus, label_ranks, predicted_ranks)
        Lm = loss_natural_log(s_minus, label_ranks, predicted_ranks)
        grad_fd[i] = (Lp - Lm) / (2 * eps)

    diff = np.max(np.abs(grad_an - grad_fd))
    rel = diff / max(np.max(np.abs(grad_fd)), 1e-12)
    print(f"seed={seed}, n={n}")
    print(f"  max|grad_analytic - grad_fd|     = {diff:.2e}")
    print(f"  max relative err                  = {rel:.2e}")

    # Hessian check: Algorithm 1 of the paper uses h_ij = 2*p*(1-p)*|Delta|,
    # which gives a HESSIAN OF 2x the true diagonal of the gradient. This is
    # the standard LambdaRank convention (Burges 2010, XGBoost rank:ndcg)
    # and is a deliberate damping factor for the Newton update, not an error.
    # We therefore check that hess_an / 2 matches FD.
    hess_fd = np.zeros(n)
    for i in range(n):
        s_plus = scores.copy(); s_plus[i] += eps
        s_minus = scores.copy(); s_minus[i] -= eps
        g_plus, _ = analytic_grad_hess(s_plus, label_ranks, predicted_ranks)
        g_minus, _ = analytic_grad_hess(s_minus, label_ranks, predicted_ranks)
        hess_fd[i] = (g_plus[i] - g_minus[i]) / (2 * eps)

    hd = np.max(np.abs(hess_an / 2.0 - hess_fd))
    hr = hd / max(np.max(np.abs(hess_fd)), 1e-12)
    print(f"  max|hess_analytic/2 - hess_fd_diag| = {hd:.2e}")
    print(f"  max relative err                    = {hr:.2e}")
    print(f"  (Algorithm 1 uses 2x scaling by LambdaRank convention)")

    # Sanity: gradient should sum to zero (pairwise: each pair contributes
    # +lam to one and -lam to the other).
    print(f"  sum(grad) = {grad_an.sum():.2e}  (should be ~0)")
    print()
    return rel, hr


if __name__ == "__main__":
    print("Finite-difference correctness check for LambdaRankIC gradient")
    print("=" * 60)
    max_rel_g = 0.0
    max_rel_h = 0.0
    for seed in range(5):
        rel_g, rel_h = run_check(seed=seed, n=10)
        max_rel_g = max(max_rel_g, rel_g)
        max_rel_h = max(max_rel_h, rel_h)
    print("=" * 60)
    print(f"Worst-case relative gradient error across all seeds:  {max_rel_g:.2e}")
    print(f"Worst-case relative Hessian error  across all seeds:  {max_rel_h:.2e}")
    if max_rel_g < 1e-4 and max_rel_h < 1e-3:
        print("PASS: analytic gradient and Hessian match finite differences.")
    else:
        print("FAIL: discrepancy too large. Investigate the kernel.")
