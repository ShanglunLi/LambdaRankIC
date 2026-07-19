"""
LambdaRankICPredictor: XGBoost-based predictor implementing LambdaRankIC.

Slots into the existing RollingWindowBacktester pipeline. Matches the
train(**kwargs) / predict(**kwargs) interface of the other predictors
(EqualWeightPredictor, MACorrPredictor, etc).

Usage in main.py:
    from functions.lambda_rank_ic_predictor import LambdaRankICPredictor

    models = {
        'Equal Weight': EqualWeightPredictor(),
        ...
        'LambdaRankIC (raw)':         LambdaRankICPredictor(use_transformed=False),
        'LambdaRankIC (transformed)': LambdaRankICPredictor(use_transformed=True),
    }

Inside the rolling backtester, train() receives:
  - historical_exposures              (T_train, N, K) raw factor exposures
  - historical_returns                DataFrame (T_train, N) raw returns
  - historical_exposures_transformed  (T_train, N, K) van der Waerden transformed
  - historical_returns_transformed    (T_train, N) van der Waerden transformed returns

And predict() receives:
  - factor_exposures              (N, K) raw factor exposures for the test month
  - factor_exposures_transformed  (N, K) transformed factor exposures

The predictor:
  1. Splits the T_train months into 96 train + 24 validation
     (configurable via train_val_split).
  2. Builds an XGBoost DMatrix per split with group sizes = stocks-per-month.
  3. Fits with custom obj=LambdaRankIC and custom metric=mean Rank IC,
     using early_stopping_rounds=30.
  4. predict() returns a length-N array of scores, with NaN for stocks
     whose feature row is all-NaN (so the downstream valid_mask logic in
     standalone_process_period works correctly).
"""

from __future__ import annotations

import numpy as np
import warnings

import xgboost as xgb

from functions.lambda_rank_ic_objective import (
    make_lambda_rank_ic_obj,
    make_rank_ic_eval,
    make_rank_ic_eval_dispatch,
    compute_label_ranks,
)


class LambdaRankICPredictor:
    """
    XGBoost LambdaMART predictor with the LambdaRankIC custom objective.

    Parameters
    ----------
    use_transformed : bool, default False
        If True, use the van der Waerden-transformed exposures
        (historical_exposures_transformed / factor_exposures_transformed).
        If False, use raw EOM_aligned_factors / factor_exposures (XGBoost
        handles the NaNs natively).
    train_val_split : int, default 96
        Number of training months in the train/val split. The remaining
        months in the training window are used for validation and early
        stopping. With train_window=120 in your backtester, leaving 24
        months for validation matches your stated preference.
    max_boost_rounds : int, default 1000
        Hard cap on boosting rounds. Early stopping usually triggers
        well before this.
    early_stopping_rounds : int, default 30
        Stop if the mean validation Rank IC does not improve for this
        many consecutive rounds.
    learning_rate : float, default 0.05
    max_depth : int, default 6
    subsample : float, default 1.0
    colsample_bytree : float, default 1.0
    min_child_weight : float, default 1.0
    nthread : int, default 1
        Threads for XGBoost's internal tree building. Set to 1 to avoid
        oversubscription when running inside joblib's outer parallelism.
    verbose : bool, default False
        If True, print per-iteration validation Rank IC during training.
    """

    def __init__(
        self,
        use_transformed: bool = False,
        train_val_split: int = 96,
        max_boost_rounds: int = 1000,
        early_stopping_rounds: int = 30,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        min_child_weight: float = 1.0,
        delta_mode: str = "rank_ic",
        tail_power: float = 0.0,
        relevance_buckets=None,
        nthread: int = 1,
        verbose: bool = False,
    ):
        if delta_mode not in ("rank_ic", "ndcg"):
            raise ValueError(
                f"delta_mode must be 'rank_ic' or 'ndcg', got {delta_mode!r}"
            )
        if relevance_buckets is not None and delta_mode != "ndcg":
            raise ValueError(
                "relevance_buckets is only meaningful for delta_mode='ndcg'"
            )
        self.use_transformed = use_transformed
        self.train_val_split = train_val_split
        self.max_boost_rounds = max_boost_rounds
        self.early_stopping_rounds = early_stopping_rounds
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.delta_mode = delta_mode
        self.tail_power = tail_power
        self.relevance_buckets = relevance_buckets
        self.nthread = nthread
        self.verbose = verbose

        self.booster_ = None
        self.best_iteration_ = None
        self.n_features_ = None

    # ------------------------------------------------------------------
    # Internal: flatten (T, N, K) exposures + (T, N) returns into rows
    # ------------------------------------------------------------------
    @staticmethod
    def _flatten_month_groups(exposures_3d, returns_2d):
        """
        Convert (T, N, K) exposures and (T, N) returns into a flat
        (sum_t n_t, K) feature matrix and (sum_t n_t,) label vector,
        with a group_sizes array recording how many rows per month.

        Rows where the LABEL is NaN are dropped. Rows where features are
        all-NaN but label is present are kept (XGBoost handles missing).
        Rows where the label is finite but ALL features are NaN are also
        dropped because they contribute no learning signal and break
        ranking (the model has no way to score them differentially).
        """
        if hasattr(returns_2d, "values"):
            returns_2d = returns_2d.values
        returns_2d = np.asarray(returns_2d, dtype=np.float64)
        exposures_3d = np.asarray(exposures_3d, dtype=np.float64)

        T, N, K = exposures_3d.shape
        if returns_2d.shape != (T, N):
            raise ValueError(
                f"returns shape {returns_2d.shape} does not match "
                f"exposures shape {(T, N, K)}"
            )

        feat_chunks = []
        lab_chunks = []
        group_sizes = []

        for t in range(T):
            X_t = exposures_3d[t]            # (N, K)
            y_t = returns_2d[t]              # (N,)
            label_ok = ~np.isnan(y_t)
            feat_any = ~np.all(np.isnan(X_t), axis=1)
            keep = label_ok & feat_any
            if not np.any(keep):
                continue
            feat_chunks.append(X_t[keep])
            lab_chunks.append(y_t[keep])
            group_sizes.append(int(keep.sum()))

        if not feat_chunks:
            return (
                np.empty((0, K), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.int64),
            )

        X = np.concatenate(feat_chunks, axis=0)
        y = np.concatenate(lab_chunks, axis=0)
        g = np.asarray(group_sizes, dtype=np.int64)
        return X, y, g

    def _pick_features(self, kwargs, raw_key, transformed_key):
        if self.use_transformed:
            v = kwargs.get(transformed_key)
            if v is None:
                raise ValueError(
                    f"LambdaRankICPredictor(use_transformed=True) requires "
                    f"'{transformed_key}' in kwargs."
                )
            return v
        else:
            v = kwargs.get(raw_key)
            if v is None:
                raise ValueError(
                    f"LambdaRankICPredictor(use_transformed=False) requires "
                    f"'{raw_key}' in kwargs."
                )
            return v

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def train(self, **kwargs):
        """
        Fit the model on the historical training window.

        Required kwargs (one set or the other depending on use_transformed):
            historical_exposures                (T_train, N, K)
            historical_returns                  (T_train, N) DataFrame or array
        or
            historical_exposures_transformed    (T_train, N, K)
            historical_returns_transformed      (T_train, N) array

        Note: historical_returns_transformed is used as the LABEL only when
        use_transformed=True. Labels enter the objective only via their
        within-group ranks, so transformed vs raw labels are equivalent for
        ranking — but using the matching transformed pair keeps the A/B
        comparison clean.
        """
        exposures = self._pick_features(
            kwargs,
            raw_key="historical_exposures",
            transformed_key="historical_exposures_transformed",
        )
        if self.use_transformed:
            returns = kwargs.get("historical_returns_transformed")
            if returns is None:
                # Fall back to raw returns — ranks are identical anyway.
                returns = kwargs.get("historical_returns")
        else:
            returns = kwargs.get("historical_returns")
        if returns is None:
            raise ValueError(
                "LambdaRankICPredictor.train: 'historical_returns' "
                "(or '...transformed' when use_transformed=True) required."
            )

        X_all, y_all, g_all = self._flatten_month_groups(exposures, returns)
        if X_all.shape[0] == 0:
            warnings.warn(
                "LambdaRankICPredictor.train: no usable training data.",
                RuntimeWarning,
            )
            self.booster_ = None
            return

        self.n_features_ = X_all.shape[1]

        # ---- Split into train / validation by month (chronological).
        T_total = len(g_all)
        n_train_months = min(self.train_val_split, max(T_total - 1, 1))
        train_g = g_all[:n_train_months]
        val_g = g_all[n_train_months:]
        n_train_rows = int(train_g.sum())

        X_tr = X_all[:n_train_rows]
        y_tr = y_all[:n_train_rows]
        X_val = X_all[n_train_rows:]
        y_val = y_all[n_train_rows:]

        # ---- Compute within-group label ranks for the custom objective.
        tr_label_ranks = compute_label_ranks(y_tr, train_g)

        # ---- Build DMatrices. We need a placeholder label since XGBoost
        # requires one; we pass the within-group ranks as the dmatrix label
        # for traceability (the custom objective ignores it and uses the
        # captured tr_label_ranks).
        dtrain = xgb.DMatrix(X_tr, label=tr_label_ranks)
        dtrain.set_group(train_g)

        evals = [(dtrain, "train")]
        val_label_ranks = None
        if len(val_g) > 0 and X_val.shape[0] > 0:
            val_label_ranks = compute_label_ranks(y_val, val_g)
            dval = xgb.DMatrix(X_val, label=val_label_ranks)
            dval.set_group(val_g)
            evals.append((dval, "val"))
        else:
            dval = None

        # ---- Build custom objective & eval metric closures.
        custom_obj = make_lambda_rank_ic_obj(
            train_g, tr_label_ranks,
            delta_mode=self.delta_mode,
            tail_power=self.tail_power,
            relevance_buckets=self.relevance_buckets,
        )
        # Build a length-dispatching eval metric so XGBoost can evaluate
        # both the train and val DMatrices using the SAME callback. The
        # routing is by prediction length, which is unique per dataset
        # when train rows != val rows (always true in practice).
        if dval is not None:
            # Safety: in the (extremely unlikely) case n_train_rows ==
            # n_val_rows, fall back to evaluating only on val. Otherwise
            # dispatch would be ambiguous.
            n_val_rows = int(val_g.sum())
            if n_train_rows == n_val_rows:
                warnings.warn(
                    "LambdaRankICPredictor: train rows == val rows; "
                    "cannot dispatch eval by length. Evaluating on val only.",
                    RuntimeWarning,
                )
                custom_eval = make_rank_ic_eval(val_g, y_val)
                evals = [(dval, "val")]  # drop train from evals
            else:
                custom_eval = make_rank_ic_eval_dispatch([
                    (train_g, y_tr),
                    (val_g, y_val),
                ])
        else:
            custom_eval = make_rank_ic_eval(train_g, y_tr)

        params = {
            "tree_method": "hist",
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "min_child_weight": self.min_child_weight,
            "nthread": self.nthread,
            "disable_default_eval_metric": 1,
            "verbosity": 0,
        }

        early_stop = (
            self.early_stopping_rounds if dval is not None else None
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.booster_ = xgb.train(
                params,
                dtrain,
                num_boost_round=self.max_boost_rounds,
                obj=custom_obj,
                custom_metric=custom_eval,
                maximize=True,
                evals=evals,
                early_stopping_rounds=early_stop,
                verbose_eval=self.verbose,
            )
        self.best_iteration_ = getattr(self.booster_, "best_iteration", None)

    def predict(self, **kwargs):
        """
        Score the current cross-section.

        Required kwargs (depending on use_transformed):
            factor_exposures                (N, K)
        or
            factor_exposures_transformed    (N, K)

        Returns
        -------
        predictions : 1D array of length N
            Score per stock. Stocks whose entire feature row is NaN receive
            NaN as the prediction; this is consistent with the existing
            predictors (EqualWeight returns NaN for all-NaN rows via
            np.nanmean's RuntimeWarning) and lets the downstream
            valid_mask = ~np.isnan(predicted_returns) catch them.
        """
        X = self._pick_features(
            kwargs,
            raw_key="factor_exposures",
            transformed_key="factor_exposures_transformed",
        )
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(
                f"predict: expected (N, K) feature matrix, got shape {X.shape}"
            )

        if self.booster_ is None:
            # No model: return NaNs of the right length.
            return np.full(X.shape[0], np.nan, dtype=np.float64)

        all_nan_rows = np.all(np.isnan(X), axis=1)
        preds = np.full(X.shape[0], np.nan, dtype=np.float64)

        if np.any(~all_nan_rows):
            X_valid = X[~all_nan_rows]
            d = xgb.DMatrix(X_valid)
            # Use the best iteration if early stopping triggered.
            if self.best_iteration_ is not None:
                raw = self.booster_.predict(
                    d, iteration_range=(0, self.best_iteration_ + 1)
                )
            else:
                raw = self.booster_.predict(d)
            preds[~all_nan_rows] = raw

        return preds
