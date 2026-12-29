# Time to Next Purchase

Estimate days until the next purchase among observed returns. This example uses the original XGBoost absolute-error settings directly, without the PyCaret orchestration layer. Model metadata and an unused quantile setting are omitted from the estimator call.

Synthetic return times depend on prior order count and recency. The example retains outcomes from 28 through 550 days and reserves a later cohort for evaluation after a 550-day gap. The seeded run gives a mean absolute error of 47.1 days versus 74.0 for the training median. About 39% of predictions fall within 30 days.

This is conditional regression. The eligibility filter uses the outcome, so this score cannot be extrapolated to all customers. The original target builder was unavailable. The synthetic time equation is a new illustration.

## Reproduce the example

Use Python 3.11 in a fresh virtual environment.

```bash
python -m pip install -r requirements.txt
python model.py
python -m pytest -q
```

This standalone reconstruction uses generated data only. All reported metrics describe the simulation. The historical dataset, database connections, fitted model files and operational configuration are excluded.
