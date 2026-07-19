"""
Diagnostics for comparing ranking models (e.g. Equal Weight vs LambdaRankIC).

Plugs directly into the `histogram_data` object returned by
RollingWindowBacktester.run_backtest(). No pipeline changes required.

`histogram_data` structure (confirmed against return_predictor.py):
    histogram_data[model_name][period] = {
        'pred_return'  : 1D array, model scores for VALID stocks that month,
        'actual_return': 1D array, realized returns for those same stocks,
        'valid_mask'   : 1D bool array over the full N-stock universe,
        'top_10_mask'  : 1D bool array over the VALID stocks,
    }

This module provides three diagnostics, matching the three "levers"
discussed:

  Diagnostic 1 -- decile_analysis():
      Where in the cross-section did ranking quality land? Builds a
      decile-by-decile realized-return table per model, plus the
      long-short (D10 - D1) spread and a sub-range IC breakdown
      (top / middle / bottom). Answers "is the model good at the top,
      the bottom, or only the middle?".

  Diagnostic 2 -- turnover_analysis():
      How much of the return gap is just extra trading? Recomputes
      top-decile portfolio returns under (a) a configurable per-trade
      cost and (b) an optional no-trade buffer band, and reports
      turnover and cost-adjusted performance.

  Diagnostic 3 -- lives in lambda_rank_ic_objective.py as
      make_lambda_rank_ic_obj(..., tail_power=...). This module provides
      a helper, summarize_tail_weighting(), to visualize what a given
      tail_power does to the pair weights before you run a full backtest.

All functions return pandas DataFrames and optionally save PNG charts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================================
# Shared helpers
# =====================================================================
def _periods_sorted(model_hist):
    """Return the periods of one model's history, sorted chronologically."""
    return sorted(model_hist.keys())


def _annualize_monthly(mean_monthly):
    """Geometric annualization of a mean monthly simple return."""
    return (1.0 + mean_monthly) ** 12 - 1.0


def _sharpe_monthly(returns):
    """Annualized Sharpe from a monthly return series (rf = 0)."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 2 or r.std(ddof=1) == 0:
        return np.nan
    return (r.mean() / r.std(ddof=1)) * np.sqrt(12)


def _max_drawdown(returns):
    """Max drawdown of a monthly simple-return series."""
    r = np.asarray(returns, dtype=float)
    r = np.nan_to_num(r, nan=0.0)
    equity = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(equity)
    dd = equity / peak - 1.0
    return dd.min() if dd.size else np.nan


# =====================================================================
# DIAGNOSTIC 1: decile-by-decile + sub-range IC
# =====================================================================
def decile_analysis(
    histogram_data,
    models=None,
    n_deciles=10,
    output_prefix="diag1_decile",
    make_plots=True,
):
    """
    For each model and each month, sort stocks into deciles by predicted
    score, then average the realized return within each decile across
    all months. Also compute Rank IC restricted to the top / middle /
    bottom sub-ranges of the prediction distribution.

    Parameters
    ----------
    histogram_data : dict
        The object from RollingWindowBacktester.run_backtest().
    models : list[str] or None
        Which model names to analyze. Default: all keys.
    n_deciles : int
        Number of buckets (10 = deciles).
    output_prefix : str
        Filename prefix for saved PNGs.
    make_plots : bool
        If True, save decile bar charts.

    Returns
    -------
    decile_table : pd.DataFrame
        Index = decile 1..n_deciles plus 'H-L'. Columns = one block of
        (Ret%, Sharpe, MDD%) per model.
    subrange_ic : pd.DataFrame
        Index = model. Columns = IC on the full cross-section, and on
        the top 20% / middle 60% / bottom 20% by prediction.
    """
    if models is None:
        models = list(histogram_data.keys())

    decile_blocks = {}
    subrange_rows = {}

    for model in models:
        model_hist = histogram_data.get(model, {})
        periods = _periods_sorted(model_hist)
        if not periods:
            continue

        # Accumulators: per-decile list of monthly mean returns
        decile_monthly = {d: [] for d in range(1, n_deciles + 1)}
        hl_monthly = []

        # Sub-range IC accumulators
        ic_full, ic_top, ic_mid, ic_bot = [], [], [], []

        for p in periods:
            d = model_hist[p]
            preds = np.asarray(d["pred_return"], dtype=float)
            acts = np.asarray(d["actual_return"], dtype=float)
            ok = ~np.isnan(preds) & ~np.isnan(acts)
            preds, acts = preds[ok], acts[ok]
            n = preds.size
            if n < n_deciles * 2:
                continue

            # ---- Decile bucketing by predicted score.
            # Rank 1 = lowest score -> decile 1; highest score -> decile 10
            order = np.argsort(preds, kind="stable")
            ranks = np.empty(n, dtype=float)
            ranks[order] = np.arange(n)
            # Map rank position to decile 1..n_deciles
            dec = np.floor(ranks / n * n_deciles).astype(int) + 1
            dec = np.clip(dec, 1, n_deciles)

            for db in range(1, n_deciles + 1):
                m = dec == db
                if m.any():
                    decile_monthly[db].append(acts[m].mean())

            top_m = dec == n_deciles
            bot_m = dec == 1
            if top_m.any() and bot_m.any():
                hl_monthly.append(acts[top_m].mean() - acts[bot_m].mean())

            # ---- Sub-range IC (Spearman) by prediction quantile.
            if n >= 20:
                q20 = np.quantile(preds, 0.80)
                q20l = np.quantile(preds, 0.20)
                top_mask = preds >= q20
                bot_mask = preds <= q20l
                mid_mask = (~top_mask) & (~bot_mask)

                rho_full, _ = spearmanr(preds, acts)
                if np.isfinite(rho_full):
                    ic_full.append(rho_full)
                for mask, acc in (
                    (top_mask, ic_top),
                    (mid_mask, ic_mid),
                    (bot_mask, ic_bot),
                ):
                    if mask.sum() >= 5:
                        rho, _ = spearmanr(preds[mask], acts[mask])
                        if np.isfinite(rho):
                            acc.append(rho)

        # ---- Aggregate decile block for this model.
        block = {}
        for db in range(1, n_deciles + 1):
            series = np.asarray(decile_monthly[db], dtype=float)
            block[(db, "Ret%")] = (
                np.nanmean(series) * 100 if series.size else np.nan
            )
            block[(db, "Sharpe")] = _sharpe_monthly(series)
            block[(db, "MDD%")] = (
                _max_drawdown(series) * 100 if series.size else np.nan
            )
        hl = np.asarray(hl_monthly, dtype=float)
        block[("H-L", "Ret%")] = (
            np.nanmean(hl) * 100 if hl.size else np.nan
        )
        block[("H-L", "Sharpe")] = _sharpe_monthly(hl)
        block[("H-L", "MDD%")] = (
            _max_drawdown(hl) * 100 if hl.size else np.nan
        )
        decile_blocks[model] = block

        subrange_rows[model] = {
            "IC_full": np.mean(ic_full) if ic_full else np.nan,
            "IC_top20": np.mean(ic_top) if ic_top else np.nan,
            "IC_mid60": np.mean(ic_mid) if ic_mid else np.nan,
            "IC_bot20": np.mean(ic_bot) if ic_bot else np.nan,
        }

    # ---- Assemble the decile table (rows = decile, cols = model x metric).
    rows = list(range(1, n_deciles + 1)) + ["H-L"]
    cols = pd.MultiIndex.from_tuples(
        [(m, metric) for m in decile_blocks
         for metric in ("Ret%", "Sharpe", "MDD%")]
    )
    decile_table = pd.DataFrame(index=rows, columns=cols, dtype=float)
    for m, block in decile_blocks.items():
        for db in rows:
            for metric in ("Ret%", "Sharpe", "MDD%"):
                decile_table.loc[db, (m, metric)] = block[(db, metric)]

    subrange_ic = pd.DataFrame(subrange_rows).T
    subrange_ic = subrange_ic[
        ["IC_full", "IC_top20", "IC_mid60", "IC_bot20"]
    ]

    # ---- Plot.
    if make_plots and decile_blocks:
        _plot_decile_returns(decile_blocks, n_deciles,
                             f"{output_prefix}_returns.png")
        _plot_subrange_ic(subrange_ic, f"{output_prefix}_subrange_ic.png")

    return decile_table, subrange_ic


def _plot_decile_returns(decile_blocks, n_deciles, path):
    models = list(decile_blocks.keys())
    x = np.arange(1, n_deciles + 1)
    width = 0.8 / max(len(models), 1)

    fig, ax = plt.subplots(figsize=(12, 6))
    for k, m in enumerate(models):
        vals = [decile_blocks[m][(d, "Ret%")] for d in x]
        ax.bar(x + (k - len(models) / 2) * width + width / 2, vals,
               width, label=m)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Decile (1 = lowest predicted, 10 = highest predicted)")
    ax.set_ylabel("Mean monthly realized return (%)")
    ax.set_title("Diagnostic 1: Realized return by predicted decile")
    ax.set_xticks(x)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_subrange_ic(subrange_ic, path):
    fig, ax = plt.subplots(figsize=(10, 5))
    cats = ["IC_full", "IC_top20", "IC_mid60", "IC_bot20"]
    x = np.arange(len(cats))
    models = list(subrange_ic.index)
    width = 0.8 / max(len(models), 1)
    for k, m in enumerate(models):
        vals = subrange_ic.loc[m, cats].values.astype(float)
        ax.bar(x + (k - len(models) / 2) * width + width / 2, vals,
               width, label=m)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Full", "Top 20%", "Middle 60%", "Bottom 20%"])
    ax.set_ylabel("Mean monthly Rank IC")
    ax.set_title("Diagnostic 1: Rank IC by prediction sub-range")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# =====================================================================
# DIAGNOSTIC 2: turnover and cost-adjusted performance
# =====================================================================
def turnover_analysis(
    histogram_data,
    models=None,
    cost_bps=15.0,
    buffer_pct=None,
    top_pct=10.0,
    output_prefix="diag2_turnover",
    make_plots=True,
):
    """
    Recompute top-decile portfolio performance accounting for trading
    cost, and optionally a no-trade buffer band to suppress churn.

    Parameters
    ----------
    histogram_data : dict
    models : list[str] or None
    cost_bps : float
        One-way transaction cost in basis points applied to the
        traded fraction each month (e.g. 15 = 0.15%). Round-trip cost
        is modeled as cost_bps applied to turnover (turnover already
        counts one side of the change).
    buffer_pct : float or None
        If set (e.g. 75), a stock currently held stays in the portfolio
        until it drops below the buffer_pct-th percentile, instead of
        being dropped as soon as it leaves the top_pct band. Reduces
        turnover. None = no buffer (original behavior).
    top_pct : float
        Portfolio = top `top_pct` percent by prediction (default 10).
    output_prefix : str
        PNG filename prefix.
    make_plots : bool

    Returns
    -------
    summary : pd.DataFrame
        Index = model. Columns = gross/net annual return, gross/net
        Sharpe, mean turnover, MDD, both with and without the buffer.
    """
    if models is None:
        models = list(histogram_data.keys())

    cost = cost_bps / 1e4  # convert bps to fraction
    rows = {}

    for model in models:
        model_hist = histogram_data.get(model, {})
        periods = _periods_sorted(model_hist)
        if len(periods) < 2:
            continue

        # We track the held set as a set of GLOBAL stock indices, derived
        # from valid_mask (full universe) + position within valid array.
        prev_global_held = None

        gross_returns = []
        net_returns = []
        turnovers = []

        for p in periods:
            d = model_hist[p]
            preds = np.asarray(d["pred_return"], dtype=float)
            acts = np.asarray(d["actual_return"], dtype=float)
            valid_mask = np.asarray(d["valid_mask"], dtype=bool)
            ok = ~np.isnan(preds) & ~np.isnan(acts)
            if ok.sum() < 10:
                continue
            preds_ok = preds[ok]
            acts_ok = acts[ok]

            # Global indices of the valid+ok stocks this month.
            valid_global = np.flatnonzero(valid_mask)
            global_ok = valid_global[ok]

            # ---- Selection band.
            thr = np.percentile(preds_ok, 100 - top_pct)
            in_band = preds_ok >= thr

            if buffer_pct is None or prev_global_held is None:
                held_local = in_band.copy()
            else:
                # Keep previously-held names until they fall below the
                # buffer percentile; add new names that enter the top band.
                buf_thr = np.percentile(preds_ok, buffer_pct)
                prev_set = prev_global_held
                is_prev = np.isin(global_ok, list(prev_set))
                keep = is_prev & (preds_ok >= buf_thr)
                held_local = in_band | keep

            if held_local.sum() == 0:
                continue

            # ---- Portfolio return (equal weight within the held set).
            port_ret = acts_ok[held_local].mean()
            gross_returns.append(port_ret)

            curr_global_held = set(global_ok[held_local].tolist())

            # ---- Turnover vs previous month (fraction of names changed).
            if prev_global_held is not None and len(prev_global_held) > 0:
                inter = len(curr_global_held & prev_global_held)
                union_prev = len(prev_global_held)
                # One-way turnover = fraction of prev portfolio replaced.
                names_left = union_prev - inter
                turnover = names_left / max(union_prev, 1)
            else:
                turnover = 1.0  # initial buy
            turnovers.append(turnover)

            # Net of cost: subtract round-trip cost on the changed fraction.
            net_returns.append(port_ret - 2.0 * cost * turnover)

            prev_global_held = curr_global_held

        if not gross_returns:
            continue

        gr = np.asarray(gross_returns)
        nr = np.asarray(net_returns)
        to = np.asarray(turnovers)

        rows[model] = {
            "Gross Annual %": _annualize_monthly(gr.mean()) * 100,
            "Net Annual %": _annualize_monthly(nr.mean()) * 100,
            "Gross Sharpe": _sharpe_monthly(gr),
            "Net Sharpe": _sharpe_monthly(nr),
            "Mean Turnover %": to.mean() * 100,
            "Net MDD %": _max_drawdown(nr) * 100,
            "Cost Drag (ann) %": (
                _annualize_monthly(gr.mean())
                - _annualize_monthly(nr.mean())
            ) * 100,
        }

    summary = pd.DataFrame(rows).T
    summary = summary[
        ["Gross Annual %", "Net Annual %", "Cost Drag (ann) %",
         "Gross Sharpe", "Net Sharpe", "Mean Turnover %", "Net MDD %"]
    ]

    if make_plots and len(summary):
        _plot_turnover(summary, buffer_pct, cost_bps,
                       f"{output_prefix}.png")

    return summary


def _plot_turnover(summary, buffer_pct, cost_bps, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    models = list(summary.index)
    x = np.arange(len(models))

    axes[0].bar(x - 0.2, summary["Gross Annual %"], 0.4, label="Gross")
    axes[0].bar(x + 0.2, summary["Net Annual %"], 0.4, label="Net")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=20, ha="right")
    axes[0].set_ylabel("Annualized return (%)")
    buf_txt = "no buffer" if buffer_pct is None else f"buffer={buffer_pct}%"
    axes[0].set_title(
        f"Gross vs Net return (cost={cost_bps}bps, {buf_txt})"
    )
    axes[0].legend()
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x, summary["Mean Turnover %"], 0.5, color="#c44")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=20, ha="right")
    axes[1].set_ylabel("Mean monthly turnover (%)")
    axes[1].set_title("Turnover by model")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# =====================================================================
# DIAGNOSTIC 3 helper: visualize tail weighting before a full backtest
# =====================================================================
def summarize_tail_weighting(n=1000, tail_powers=(0.0, 0.5, 1.0, 2.0),
                             output_path="diag3_tail_weights.png"):
    """
    Diagnostic 3 modifies the LambdaRankIC objective so that pairs
    involving extreme-ranked stocks (very high or very low true return)
    receive extra weight. The extra factor for a pair with true ranks
    (yi, yj) in 1..n is:

        w(yi, yj) = ( c(yi) * c(yj) ) ** tail_power
        where    c(y) = | 2*(rank_position) - 1 |  in [0, 1],
        rank_position = (n - y) / (n - 1)  mapped so that the BEST and
        WORST stocks get c ~ 1 and median stocks get c ~ 0.

    tail_power = 0 recovers the paper's exact objective (no tail tilt).
    Larger tail_power pushes the model to care more about getting the
    extreme winners and losers ordered correctly -- i.e. moves it from
    "pure Rank IC" toward "long-short portfolio quality".

    This function does NOT run a backtest. It just plots what the extra
    weight looks like across the rank distribution for several
    tail_power values, so you can pick sensible candidates to A/B test.

    Returns
    -------
    pd.DataFrame with the centrality multiplier per rank for each power.
    """
    ranks = np.arange(1, n + 1)
    # position in [0,1], 0 at best (rank 1), 1 at worst (rank n)
    pos = (ranks - 1) / (n - 1)
    # centrality: 1 at the extremes (pos 0 or 1), 0 at the median (pos .5)
    centrality = np.abs(2.0 * pos - 1.0)

    data = {"rank": ranks}
    fig, ax = plt.subplots(figsize=(11, 5))
    for tp in tail_powers:
        w = centrality ** tp if tp > 0 else np.ones_like(centrality)
        # For tp==0 the paper's objective is unchanged (flat weight 1).
        data[f"power={tp}"] = w
        ax.plot(ranks, w, label=f"tail_power = {tp}")
    ax.set_xlabel("True rank (1 = best stock, n = worst stock)")
    ax.set_ylabel("Per-stock extra weight multiplier")
    ax.set_title(
        "Diagnostic 3: tail-weighting profile "
        "(power=0 = paper's original objective)"
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return pd.DataFrame(data)


# =====================================================================
# Convenience: run all three and print a readable report
# =====================================================================
def run_all_diagnostics(
    histogram_data,
    models=None,
    cost_bps=15.0,
    buffer_pct=75.0,
    output_dir=".",
):
    """
    Run diagnostics 1 and 2, plus the diagnostic-3 weighting preview,
    and print a readable summary. Returns a dict of all DataFrames.
    """
    import os

    pfx = os.path.join(output_dir, "")

    print("=" * 70)
    print("DIAGNOSTIC 1: Where did the ranking quality land?")
    print("=" * 70)
    decile_table, subrange_ic = decile_analysis(
        histogram_data, models=models,
        output_prefix=pfx + "diag1_decile",
    )
    print("\nRank IC by prediction sub-range (higher = better):")
    print(subrange_ic.round(4).to_string())
    print("\nDecile H-L (long-short) summary:")
    hl = decile_table.loc["H-L"]
    print(hl.round(3).to_string())
    print("\nFull decile table saved to chart; numeric table returned.")

    print("\n" + "=" * 70)
    print(f"DIAGNOSTIC 2: Turnover & cost (cost={cost_bps}bps)")
    print("=" * 70)
    no_buf = turnover_analysis(
        histogram_data, models=models, cost_bps=cost_bps,
        buffer_pct=None, output_prefix=pfx + "diag2_nobuffer",
    )
    print("\nWithout no-trade buffer:")
    print(no_buf.round(2).to_string())

    with_buf = turnover_analysis(
        histogram_data, models=models, cost_bps=cost_bps,
        buffer_pct=buffer_pct, output_prefix=pfx + "diag2_buffer",
    )
    print(f"\nWith no-trade buffer at {buffer_pct}th percentile:")
    print(with_buf.round(2).to_string())

    print("\n" + "=" * 70)
    print("DIAGNOSTIC 3: Tail-weighting preview (no backtest)")
    print("=" * 70)
    tail_df = summarize_tail_weighting(
        output_path=pfx + "diag3_tail_weights.png"
    )
    print("Saved tail-weighting profile chart. To actually use it, pass")
    print("tail_power=<value> to LambdaRankICPredictor (see updated")
    print("objective module).")

    return {
        "decile_table": decile_table,
        "subrange_ic": subrange_ic,
        "turnover_no_buffer": no_buf,
        "turnover_with_buffer": with_buf,
        "tail_weight_profile": tail_df,
    }
