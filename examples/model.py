from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, median_absolute_error
import numpy as np
import pandas as pd


def sample(seed=42):
    rng = np.random.default_rng(seed)
    n = 16000
    dates = pd.Series(pd.date_range("2016-01-01", periods=n, freq="4h"))
    x = pd.DataFrame({"prior_orders": rng.poisson(2, n), "recency": rng.uniform(1, 365, n)})
    return rng, dates, x


def split(dates):
    cutoff = pd.Timestamp("2022-01-01")
    return dates + pd.Timedelta(days=550) < cutoff, dates >= cutoff

bprm = {
    'model_name': 'XGBRegressor',
    'objective': 'reg:absoluteerror',
    'quantile_alpha': 0.5,
    'eval_metric': 'mae',
    'n_estimators': 14,
    'max_depth': 2,
    'max_leaves': 1000,
    'max_bin': 1554,
    'grow_policy': 'lossguide',
    'learning_rate': 0.4751881860193973,
    'gamma': 0.5903892857283257,
    'min_child_weight': 0.23738279264717196,
    'max_delta_step': 0.5668453502903746,
    'subsample': 0.568174796884429,
    'colsample_bytree': 0.7864246830020198,
    'reg_alpha': 0.47015887207320656,
    'reg_lambda': 0.7314785659608455
    }


def run():
    rng, dates, x = sample()
    days = np.rint(160 + 0.6*x.recency - 24*x.prior_orders + rng.normal(0, 60, len(x)))
    observed = (days >= 28) & (days <= 550)
    train, test = split(dates)
    train &= observed
    test &= observed
    params = {k: v for k, v in bprm.items() if k not in ("model_name", "quantile_alpha")}
    model = XGBRegressor(**params, random_state=42, n_jobs=2)
    model.fit(x[train], days[train])
    pred = model.predict(x[test])
    return dict(mae=mean_absolute_error(days[test], pred),
                median_error=median_absolute_error(days[test], pred),
                within_30=np.mean(abs(pred-days[test]) <= 30),
                baseline_mae=np.mean(abs(days[test]-np.median(days[train]))))


if __name__ == "__main__":
    print(run())
