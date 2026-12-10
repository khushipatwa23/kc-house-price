"""CatBoost vs the neural network on identical features, folds and time test.

Run from the repository root (needs: pip install catboost):
    python experiments/catboost_compare.py

Neural network reference (same folds, same features):
    5-fold grouped CV : R2 0.9215 | MAE $58,089 | MAPE 11.01%
    Time test (train to Feb 2015, test Mar-May 2015): R2 0.9110 | MAPE 11.52%
"""
import time
import numpy as np
import pandas as pd
import joblib
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from housing_features import HouseFeatureBuilder, NeighbourPriceEncoder

df = pd.read_csv(ROOT / "data" / "kc_house_data.csv")
X = df.drop(columns=["price"])
y = df["price"]
groups = df["id"]
dates = pd.to_datetime(df["date"].str[:8], format="%Y%m%d")


class CatBoostWithZip(BaseEstimator, RegressorMixin):
    """CatBoost that treats zipcode as a native categorical feature."""

    def __init__(self, iterations=3000, learning_rate=0.03, depth=8, l2_leaf_reg=3.0, random_state=0):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.random_state = random_state

    def fit(self, X, y):
        self.model_ = CatBoostRegressor(
            iterations=self.iterations, learning_rate=self.learning_rate, depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg, loss_function="RMSE", random_seed=self.random_state,
            verbose=False, thread_count=-1)
        self.model_.fit(X, y, cat_features=["zipcode"])
        return self

    def predict(self, X):
        return self.model_.predict(X)


def build(**params):
    # same feature pipeline as the neural network; target = log(price)
    pipe = Pipeline([("features", HouseFeatureBuilder()),
                     ("neighbours", NeighbourPriceEncoder()),
                     ("model", CatBoostWithZip(**params))])
    return TransformedTargetRegressor(pipe, func=np.log, inverse_func=np.exp)


def report(name, actual, pred):
    print(f"{name:52s} R2={r2_score(actual, pred):.4f}  RMSE=${root_mean_squared_error(actual, pred):,.0f}  "
          f"MAE=${mean_absolute_error(actual, pred):,.0f}  MAPE={100 * mean_absolute_percentage_error(actual, pred):.2f}%")


# 1) Same 5-fold grouped cross-validation as the neural network
cv = GroupKFold(n_splits=5, shuffle=True, random_state=0)
settings = [dict(depth=6), dict(depth=8), dict(depth=8, l2_leaf_reg=10.0)]
best = None
for params in settings:
    oof = np.zeros(len(y))
    fold_r2 = []
    t = time.time()
    for tr, te in cv.split(X, y, groups):
        m = build(**params).fit(X.iloc[tr], y.iloc[tr])
        oof[te] = m.predict(X.iloc[te])
        fold_r2.append(r2_score(y.iloc[te], oof[te]))
    r2 = r2_score(y, oof)
    report(f"CatBoost {params} CV ({time.time() - t:.0f}s)", y, oof)
    print("    per-fold R2:", [round(v, 4) for v in fold_r2])
    if best is None or r2 > best[0]:
        best = (r2, params)
print("NN reference CV                                       R2=0.9215  MAE=$58,089  MAPE=11.01%")
print("NN per-fold R2 for comparison: run the notebook's cross-validation; NN fold R2 sd was 0.004")

# 2) Same time-ordered test as the neural network
cut = pd.Timestamp("2015-03-01")
tr, te = dates < cut, dates >= cut
m = build(**best[1]).fit(X[tr], y[tr])
report(f"CatBoost {best[1]} time test (Mar-May 2015)", y[te], m.predict(X[te]))
print("NN reference time test                                R2=0.9110  MAPE=11.52%")

# 3) Final CatBoost model on all data, saved like the NN
final = build(**best[1]).fit(X, y)
joblib.dump(final, ROOT / "experiments" / "house_price_catboost.joblib", compress=3)
print("saved house_price_catboost.joblib with", best[1])
