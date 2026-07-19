# LambdaRankIC

A learning-to-rank objective for financial cross-sectional prediction that
**directly optimizes Rank IC** (the rank correlation between predicted scores
and realized returns), implemented as a custom **XGBoost** objective.

Standard regression losses optimize pointwise error, which is only loosely
related to the metric quant strategies actually care about — the cross-sectional
rank correlation between predictions and returns. LambdaRankIC borrows the
LambdaRank pairwise-gradient trick from learning-to-rank and derives a
closed-form lambda gradient whose scaling factor is proportional to the change
in Rank IC (or NDCG) from swapping a pair of stocks.

The pairwise Delta weighting is

```
Delta_ij = 12 * |r_hat_j - r_hat_i| * |y_tilde_i - y_tilde_j| / (n * (n^2 - 1))
```

where `r_hat` are predicted ranks and `y_tilde` are true label ranks within one
cross-section (one month of stocks).

## What it does

- **`functions/lambda_rank_ic_objective.py`** — the core. Numba-jitted
  gradient/Hessian for the LambdaRankIC objective, a `rank_ic` delta mode and an
  `ndcg` delta mode (with optional relevance bucketing), plus a Rank-IC
  evaluation metric. Exposes `make_lambda_rank_ic_obj(...)` and
  `make_rank_ic_eval(...)` for use with `xgb.train(..., obj=..., custom_metric=...)`.
- **`functions/lambda_rank_ic_predictor.py`** — `LambdaRankICPredictor`, an
  XGBoost wrapper with a `train(**kwargs)` / `predict(**kwargs)` interface. It
  handles chronological train/validation splitting, grouping rows by month, and
  dropping NaN-label rows. Constructor options include `use_transformed`,
  `delta_mode` (`'rank_ic'` or `'ndcg'`), and `relevance_buckets`.
- **`functions/model_diagnostics.py`** — `run_all_diagnostics(...)`: decile
  tables, sub-range IC, and turnover (with/without a rebalancing buffer) for
  comparing methods.

## Repository layout

```
LambdaRankIC/
└── functions/
    ├── lambda_rank_ic_objective.py     # core objective + metrics
    ├── lambda_rank_ic_predictor.py     # XGBoost predictor wrapper
    ├── model_diagnostics.py            # decile / IC / turnover diagnostics
    ├── validate_noiseless.py           # noiseless sanity-check driver
    ├── test_dispatch_eval.py           # objective dispatch tests
    ├── test_gradient_correctness.py    # finite-difference gradient checks
    └── test_relevance_buckets.py       # NDCG bucketing tests
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Minimal example wiring the objective into XGBoost:

```python
import numpy as np, xgboost as xgb
from functions.lambda_rank_ic_objective import make_lambda_rank_ic_obj, make_rank_ic_eval

# group_sizes: number of stocks per month; label_ranks: within-group rank of the label
obj  = make_lambda_rank_ic_obj(group_sizes, label_ranks)
feval = make_rank_ic_eval(group_sizes)
booster = xgb.train({"max_depth": 4, "eta": 0.05}, dtrain,
                    num_boost_round=200, obj=obj, custom_metric=feval)
```

Or use the higher-level predictor:

```python
from functions.lambda_rank_ic_predictor import LambdaRankICPredictor
model = LambdaRankICPredictor(use_transformed=True, delta_mode='rank_ic')
model.train(historical_exposures=..., historical_returns=...,
            historical_exposures_transformed=..., historical_returns_transformed=...)
preds = model.predict(factor_exposures=..., factor_exposures_transformed=...)
```

The predictor implements the same `train`/`predict` interface as the predictors
in the companion **IC_weight** project, so it can be dropped straight into that
project's `RollingWindowBacktester`.

## Tests

The objective is covered by a small test/validation suite:

```bash
# Run from the repository root:
python functions/test_dispatch_eval.py
python functions/test_gradient_correctness.py
python functions/validate_noiseless.py

# test_relevance_buckets.py imports the objective by bare name, so run it
# from inside the functions/ directory:
cd functions && python test_relevance_buckets.py
```

## Reference

Lin, Su, Yang (2026), *LambdaRankIC: Directly Optimizing Rank IC for Financial
Prediction* (as cited in the source).

## License

Released under the MIT License. See [LICENSE](LICENSE).
