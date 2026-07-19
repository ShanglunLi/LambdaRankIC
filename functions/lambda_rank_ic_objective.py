"""
LambdaRankIC custom objective for XGBoost.

Implements the closed-form lambda gradient from:
    Lin, Su, Yang (2026), "LambdaRankIC: Directly Optimizing Rank IC for
    Financial Prediction", arXiv:2605.00501.

The Delta scaling factor used in the LambdaRank pairwise weighting is:

    Delta_ij = 12 * |r_hat_j - r_hat_i| * |y_tilde_i - y_tilde_j| / (n * (n^2 - 1))

where r_hat are predicted ranks (1 = highest score) and y_tilde are true
label ranks within the same group (cross-section of stocks for one month).

This module exposes:
  * make_lambda_rank_ic_obj(group_sizes, label_ranks): factory returning a
    callable suitable for xgb.train(..., obj=...). It builds the per-row
    gradient and Hessian using a Numba-jitted inner loop.
  * make_rank_ic_eval(group_sizes): factory returning an evaluation metric
    suitable for xgb.train(..., custom_metric=...) that reports the mean
    monthly Rank IC across the groups in the evaluation set.

Implementation notes:
  - The "sigma" steepness parameter in Eq. (5) of the paper is set to 1.0
    to match Algorithm 1 of the paper, which uses p = sigmoid(s_i - s_j).
  - Pair iteration: we iterate over all unordered pairs (i, j) within each
    group. For groups of size n this is O(n^2). With ~1500 stocks per
    month, this is ~1.1M pairs per group; well within Numba reach.
  - All-NaN-label rows: rows with NaN label are dropped from each group
    upstream (in the predictor), so this module always sees clean labels.
  - The first call incurs ~3-5s of Numba JIT compilation overhead; all
    subsequent calls are at compiled speed.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.stats import spearmanr


# ---------------------------------------------------------------------------
# Numba inner kernel: gradient & Hessian for one group
# ---------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _grad_hess_one_group(scores, label_ranks, gains, idcg,
                         grad_out, hess_out,
                         delta_mode, tail_power):
    """
    Compute per-row gradient and Hessian for one group (one month).

    Parameters
    ----------
    scores : 1D float64 array of length n
        Raw model output for each stock in this group.
    label_ranks : 1D float64 array of length n
        True label ranks (1 = highest return, n = lowest return). Must
        contain a permutation of {1, ..., n} with no ties.
    gains : 1D float64 array of length n
        Precomputed per-row gain g(y_tilde) used by Delta NDCG. For
        delta_mode == 0 (RankIC) this array is ignored.
    idcg : float
        Precomputed Ideal DCG for this group (the normalizer of NDCG).
        For delta_mode == 0 (RankIC) this value is ignored.
    grad_out, hess_out : 1D float64 output arrays of length n
    delta_mode : int
        0 -> Delta RankIC (paper's Eq. 11, our default).
        1 -> Delta NDCG (paper's Eq. 14; the LambdaMART standard).
    tail_power : float
        Optional tail-weighting exponent applied ONLY when delta_mode == 0.
        See module docstring for diagnostic 3.
    """
    n = scores.shape[0]
    if n < 2:
        return

    # ---- Step 1: derive predicted ranks from scores (1 = highest score).
    order = np.argsort(-scores)
    predicted_ranks = np.empty(n, dtype=np.float64)
    for k in range(n):
        predicted_ranks[order[k]] = k + 1.0

    denom = n * (n * n - 1)  # only used in delta_mode == 0

    for ii in range(n):
        for jj in range(ii + 1, n):
            i = ii
            j = jj
            yi = label_ranks[i]
            yj = label_ranks[j]

            if yi == yj:
                continue

            # Ensure i is the stock that SHOULD rank above j (smaller label
            # rank value = higher realized return).
            if yi > yj:
                i, j = j, i
                yi, yj = yj, yi

            ri = predicted_ranks[i]
            rj = predicted_ranks[j]

            # ---- Compute the per-pair Delta scaling factor.
            if delta_mode == 0:
                # Delta RankIC (paper's Eq. 11). Symmetric across positions.
                delta = 12.0 * abs(rj - ri) * abs(yi - yj) / denom

                # Optional tail weighting (diagnostic 3). Only meaningful
                # for RankIC: NDCG is already top-heavy by construction.
                if tail_power > 0.0:
                    pos_i = (yi - 1.0) / (n - 1.0)
                    pos_j = (yj - 1.0) / (n - 1.0)
                    c_i = abs(2.0 * pos_i - 1.0)
                    c_j = abs(2.0 * pos_j - 1.0)
                    tail_w = (c_i * c_j) ** tail_power
                    delta = delta * tail_w
            else:
                # Delta NDCG (paper's Eq. 14): |g_i - g_j|/IDCG * |1/log2(1+r_i) - 1/log2(1+r_j)|.
                # gains are precomputed once per group; r_i, r_j change per round.
                if idcg <= 0.0:
                    delta = 0.0
                else:
                    g_i = gains[i]
                    g_j = gains[j]
                    # log2(1+r) = log(1+r)/log(2). Use natural log; the log(2)
                    # constant cancels in the difference (both terms divided
                    # by log(2)) -- but to match the paper's formula exactly
                    # we keep the explicit log2 factor.
                    inv_log_i = 1.0 / (np.log(1.0 + ri) / np.log(2.0))
                    inv_log_j = 1.0 / (np.log(1.0 + rj) / np.log(2.0))
                    delta = abs(g_i - g_j) * abs(inv_log_i - inv_log_j) / idcg

            # ---- LambdaRank pair gradient/Hessian (identical for both modes).
            diff = scores[i] - scores[j]
            if diff >= 0.0:
                ez = np.exp(-diff)
                p = 1.0 / (1.0 + ez)
            else:
                ez = np.exp(diff)
                p = ez / (1.0 + ez)

            lam_ij = (p - 1.0) * delta
            h_ij = 2.0 * p * (1.0 - p) * delta

            grad_out[i] += lam_ij
            grad_out[j] -= lam_ij
            hess_out[i] += h_ij
            hess_out[j] += h_ij


@njit(cache=True, fastmath=True)
def _grad_hess_all_groups(scores, label_ranks, gains, idcgs,
                          group_starts, group_ends,
                          grad_out, hess_out,
                          delta_mode, tail_power):
    """
    Apply _grad_hess_one_group across every group.

    group_starts[g] and group_ends[g] define the half-open row range
    [start, end) for group g. idcgs[g] is the precomputed Ideal DCG for
    group g (used only when delta_mode == 1). gains is a flat array of
    per-row gains (used only when delta_mode == 1). tail_power is passed
    through to the kernel and only takes effect when delta_mode == 0.
    """
    n_groups = group_starts.shape[0]
    for g in range(n_groups):
        s = group_starts[g]
        e = group_ends[g]
        if e - s < 2:
            continue
        _grad_hess_one_group(
            scores[s:e],
            label_ranks[s:e],
            gains[s:e],
            idcgs[g],
            grad_out[s:e],
            hess_out[s:e],
            delta_mode,
            tail_power,
        )


# ---------------------------------------------------------------------------
# Factories: build the (obj, eval) callables that XGBoost expects
# ---------------------------------------------------------------------------
def _build_group_index(group_sizes):
    """Convert group_sizes -> (group_starts, group_ends) for slicing."""
    group_sizes = np.asarray(group_sizes, dtype=np.int64)
    ends = np.cumsum(group_sizes)
    starts = ends - group_sizes
    return starts.astype(np.int64), ends.astype(np.int64)


def _compute_gains_and_idcg(label_ranks, group_starts, group_ends,
                            relevance_buckets=None):
    """
    Precompute per-row "gain" g(y_tilde) and per-group Ideal DCG.

    Two modes:

    (a) relevance_buckets is None (default).
        Use the *normalized rank* gain
            gain(y_tilde) = 2 ** ((n - y_tilde + 1) / n) - 1
        so the best-ranked stock (y_tilde = 1) has gain = 1, the worst
        (y_tilde = n) has gain ~= ln(2)/n. This avoids the overflow that
        would come from a literal reading of the paper's Eq. 14
        g(y) = 2 ** y - 1 with y in {1, ..., n} for n=1500 stocks.
        Top-vs-bottom gain ratio: ~n / ln(2), so ~2000 for n=1500.

    (b) relevance_buckets = B (positive integer).
        Quantize y_tilde into B equal-sized buckets within each group:
            b = ceil( (n - y_tilde + 1) * B / n )      in {1, ..., B}
            gain = 2 ** b - 1
        b = B for the top 1/B fraction of stocks ("D10"-like),
        b = 1 for the bottom 1/B fraction. This is the standard
        LambdaMART convention with integer relevance grades and makes
        NDCG dramatically more top-heavy as B grows:
            B = 5   -> top-vs-bottom ratio    31:1
            B = 10  ->                       1023:1   ("decile")
            B = 20  ->                  ~1,000,000:1
        Useful range: B in [5, 20]. Beyond ~25 the ratio is so extreme
        that only top-bucket pairs contribute meaningfully to the
        gradient.

    Within each bucket, all stocks share the SAME gain, so pairs of two
    stocks in the same bucket contribute zero Delta -- the kernel
    effectively gets no signal to distinguish them. This is a deliberate
    coarseness/emphasis tradeoff that the caller controls.

    IDCG[g] is computed from the ranked sequence of gains (best stock
    first), as the standard DCG normalizer.
    """
    n_rows = int(group_ends[-1]) if len(group_ends) > 0 else 0
    gains = np.empty(n_rows, dtype=np.float64)
    idcgs = np.zeros(len(group_starts), dtype=np.float64)

    log2 = np.log(2.0)

    def _gain_from_rank(rank, n_g):
        """Compute the gain for within-group rank `rank` (1 = best)."""
        if relevance_buckets is None:
            return (2.0 ** ((n_g - rank + 1.0) / n_g)) - 1.0
        else:
            B = int(relevance_buckets)
            # Map rank in [1..n_g] -> bucket in [1..B], with rank 1 -> B.
            # Use ceiling so the top 1/B fraction lands in bucket B exactly.
            top_pos = n_g - rank + 1  # 1..n_g, with 1 = worst, n_g = best
            b = int(np.ceil(top_pos * B / n_g))
            if b < 1:
                b = 1
            if b > B:
                b = B
            return (2.0 ** b) - 1.0

    for g in range(len(group_starts)):
        s = int(group_starts[g])
        e = int(group_ends[g])
        n_g = e - s
        if n_g == 0:
            continue
        for k in range(s, e):
            y = label_ranks[k]
            gains[k] = _gain_from_rank(y, n_g)
        # IDCG: position k (1-indexed) holds the k-th best stock, whose
        # within-group rank is k. Sum g(k) / log2(1+k).
        idcg = 0.0
        for k in range(1, n_g + 1):
            g_k = _gain_from_rank(k, n_g)
            idcg += g_k / (np.log(1.0 + k) / log2)
        idcgs[g] = idcg
    return gains, idcgs


def make_lambda_rank_ic_obj(group_sizes, label_ranks,
                            delta_mode="rank_ic", tail_power=0.0,
                            relevance_buckets=None):
    """
    Build a custom XGBoost objective for LambdaRank-style ranking.

    Parameters
    ----------
    group_sizes : array-like of int
        Number of rows per group, in the order rows appear in the DMatrix.
        Same as what you'd pass to DMatrix.set_group(). sum(group_sizes)
        must equal the number of rows.
    label_ranks : 1D float64 array of length sum(group_sizes)
        Precomputed true rank of each row WITHIN its group. Rank 1 = highest
        return (most relevant), rank n = lowest return.
    delta_mode : {"rank_ic", "ndcg"}, default "rank_ic"
        Choice of pair scaling factor:
        - "rank_ic" -> Delta RankIC from the paper's Eq. 11 (default; weights
          all positions symmetrically, optimizes full-cross-section IC).
        - "ndcg" -> Delta NDCG from the paper's Eq. 14 (standard LambdaMART
          convention; top-heavy, concentrates learning on the highest
          predicted positions).
        Use this to A/B test the paper's central claim on your own data.
    tail_power : float, default 0.0
        Diagnostic-3 tail-weighting exponent. ONLY APPLIES to delta_mode
        == "rank_ic". For "ndcg" it is ignored (NDCG is already top-heavy).
        0.0 reproduces the paper's exact objective. Values > 0 up-weight
        pairs that involve extreme-ranked (best/worst) stocks, tilting the
        model from pure Rank IC toward long-short portfolio quality.
        Typical A/B values: 0.5, 1.0, 2.0.
    relevance_buckets : int or None, default None
        ONLY APPLIES to delta_mode == "ndcg". Controls the gain function:
        - None: normalized continuous-rank gain (top-vs-bottom ratio ~2000
          for n=1500). This is the current default behavior.
        - integer B: quantize within-month ranks into B buckets, then use
          g(b) = 2**b - 1 with b in {1, ..., B}. Larger B = more
          top-heavy. Useful range: 5-20. B=10 gives a 1023:1 top-vs-
          bottom ratio (the "decile relevance" idea); B=20 gives ~10^6:1.
          Within a bucket, all stocks share the same gain, so pairs of
          stocks in the same bucket contribute zero gradient -- this is
          the granularity/emphasis tradeoff. Beyond ~25, only top-bucket
          pairs effectively train the model.

    Returns
    -------
    obj : callable(y_pred, dtrain) -> (grad, hess)
        Function with the signature XGBoost expects for `obj=` argument.
    """
    if delta_mode not in ("rank_ic", "ndcg"):
        raise ValueError(
            f"delta_mode must be 'rank_ic' or 'ndcg', got {delta_mode!r}"
        )
    if relevance_buckets is not None:
        if delta_mode != "ndcg":
            raise ValueError(
                "relevance_buckets is only meaningful for delta_mode='ndcg'"
            )
        if not isinstance(relevance_buckets, (int, np.integer)) \
                or relevance_buckets < 2:
            raise ValueError(
                f"relevance_buckets must be a positive integer >= 2, "
                f"got {relevance_buckets!r}"
            )

    delta_mode_int = 0 if delta_mode == "rank_ic" else 1

    group_starts, group_ends = _build_group_index(group_sizes)
    label_ranks = np.ascontiguousarray(label_ranks, dtype=np.float64)
    n_rows = int(group_ends[-1]) if len(group_ends) > 0 else 0
    tail_power = float(tail_power)

    if delta_mode == "ndcg":
        gains, idcgs = _compute_gains_and_idcg(
            label_ranks, group_starts, group_ends,
            relevance_buckets=relevance_buckets,
        )
    else:
        gains = np.zeros(n_rows, dtype=np.float64)
        idcgs = np.zeros(len(group_starts), dtype=np.float64)

    def obj(y_pred, dtrain):
        scores = np.ascontiguousarray(np.asarray(y_pred, dtype=np.float64))
        if scores.shape[0] != n_rows:
            raise ValueError(
                f"obj: predictions length {scores.shape[0]} != "
                f"expected {n_rows}"
            )
        grad = np.zeros(n_rows, dtype=np.float64)
        hess = np.zeros(n_rows, dtype=np.float64)
        _grad_hess_all_groups(
            scores, label_ranks, gains, idcgs,
            group_starts, group_ends, grad, hess,
            delta_mode_int, tail_power,
        )
        # XGBoost needs strictly positive Hessian for the Newton step;
        # add a tiny floor so leaves with all-zero Hessian don't blow up.
        np.maximum(hess, 1e-16, out=hess)
        return grad, hess

    return obj


def _compute_mean_rank_ic(scores, raw_labels, group_starts, group_ends):
    """Mean Spearman correlation across groups defined by start/end slices."""
    ic_sum = 0.0
    ic_count = 0
    n_groups = len(group_starts)
    for g in range(n_groups):
        s = int(group_starts[g])
        e = int(group_ends[g])
        if e - s < 2:
            continue
        rho, _ = spearmanr(scores[s:e], raw_labels[s:e])
        if np.isfinite(rho):
            ic_sum += rho
            ic_count += 1
    return ic_sum / ic_count if ic_count > 0 else 0.0


def make_rank_ic_eval(group_sizes, raw_labels):
    """
    Build a custom XGBoost evaluation metric that reports the mean Rank IC
    across all groups in the evaluation set. Higher is better.

    Parameters
    ----------
    group_sizes : array-like of int
        Per-group row counts (same as above).
    raw_labels : 1D float64 array
        Raw labels (returns) per row. Used to compute Spearman correlation
        against predictions per group, then averaged.

    Returns
    -------
    eval_metric : callable(y_pred, dtrain) -> (name, value)
    """
    group_starts, group_ends = _build_group_index(group_sizes)
    raw_labels = np.asarray(raw_labels, dtype=np.float64)
    n_rows = int(group_ends[-1]) if len(group_ends) > 0 else 0

    def eval_metric(y_pred, dtrain):
        scores = np.asarray(y_pred, dtype=np.float64)
        if scores.shape[0] != n_rows:
            raise ValueError(
                f"eval: predictions length {scores.shape[0]} != "
                f"expected {n_rows}"
            )
        mean_ic = _compute_mean_rank_ic(
            scores, raw_labels, group_starts, group_ends
        )
        return "mean_rank_ic", mean_ic

    return eval_metric


def make_rank_ic_eval_dispatch(datasets):
    """
    Build a custom XGBoost evaluation metric that dispatches by prediction
    length across multiple datasets. Use this when xgb.train() is called
    with multiple entries in `evals` (e.g., both train and val), since
    XGBoost calls the SAME metric function on every dataset and only
    distinguishes them by the length of the prediction array.

    Parameters
    ----------
    datasets : list of (group_sizes, raw_labels) tuples
        One tuple per registered evaluation set. The dispatcher routes
        each call to whichever dataset matches the prediction length.

    Returns
    -------
    eval_metric : callable(y_pred, dtrain) -> (name, value)

    Raises
    ------
    Inside the returned callable: ValueError if two datasets have the
    same total row count (then length-based dispatch is ambiguous), or
    if the prediction length matches none of the datasets.
    """
    # Pre-build group index for each dataset.
    indexed = []
    seen_lengths = set()
    for group_sizes, raw_labels in datasets:
        starts, ends = _build_group_index(group_sizes)
        n_rows = int(ends[-1]) if len(ends) > 0 else 0
        if n_rows in seen_lengths:
            raise ValueError(
                f"make_rank_ic_eval_dispatch: two datasets have the same "
                f"row count {n_rows}; cannot disambiguate by length. "
                f"Add a sentinel row, or evaluate datasets separately."
            )
        seen_lengths.add(n_rows)
        indexed.append((n_rows, starts, ends,
                        np.asarray(raw_labels, dtype=np.float64)))

    def eval_metric(y_pred, dtrain):
        scores = np.asarray(y_pred, dtype=np.float64)
        npred = scores.shape[0]
        for n_rows, starts, ends, labels in indexed:
            if npred == n_rows:
                mean_ic = _compute_mean_rank_ic(scores, labels, starts, ends)
                return "mean_rank_ic", mean_ic
        raise ValueError(
            f"eval dispatch: prediction length {npred} matches none of "
            f"the registered datasets {sorted(seen_lengths)}"
        )

    return eval_metric


# ---------------------------------------------------------------------------
# Helper: compute within-group label ranks (1 = highest return)
# ---------------------------------------------------------------------------
def compute_label_ranks(labels, group_sizes):
    """
    Given a flat label array and group sizes, compute within-group ranks
    where rank 1 = highest return.

    Ties are broken by original index order (paper's Definition 1).

    Parameters
    ----------
    labels : 1D array of length sum(group_sizes)
        Raw return labels per row.
    group_sizes : array-like of int

    Returns
    -------
    1D float64 array of within-group ranks (1 = highest label).
    """
    labels = np.asarray(labels, dtype=np.float64)
    group_starts, group_ends = _build_group_index(group_sizes)
    ranks = np.empty_like(labels)
    for g in range(len(group_starts)):
        s = group_starts[g]
        e = group_ends[g]
        if e - s == 0:
            continue
        # argsort descending: index 0 is the highest label.
        # We use stable sort so ties resolve by original index (Definition 1).
        order = np.argsort(-labels[s:e], kind="stable")
        local_ranks = np.empty(e - s, dtype=np.float64)
        for k in range(e - s):
            local_ranks[order[k]] = k + 1.0
        ranks[s:e] = local_ranks
    return ranks
