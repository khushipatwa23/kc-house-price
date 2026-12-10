"""Feature engineering for the King County house-price model.

This module must be importable (same folder or on PYTHONPATH) when loading
house_price_model.joblib, because the saved pipeline uses these classes.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.neighbors import BallTree

EARTH_R_KM = 6371.0
LANDMARKS = {
    "seattle_cbd": (47.6062, -122.3321),
    "bellevue_cbd": (47.6101, -122.2015),
    "sea_airport": (47.4502, -122.3088),
    "microsoft_redmond": (47.6423, -122.1368),
}
REF_DATE = pd.Timestamp("2014-05-01")


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(a))


class HouseFeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateless cleaning + engineered property, time and geographic features.

    Input: raw columns as in kc_house_data.csv (id/price not required).
    """

    def __init__(self, rotations=(15, 30, 45, 60)):
        self.rotations = rotations

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        d = pd.to_datetime(X["date"].astype(str).str[:8], format="%Y%m%d")
        out = pd.DataFrame(index=X.index)

        # --- time of sale (lets the model learn the market trend / seasonality)
        out["sale_days"] = (d - REF_DATE).dt.days
        out["sale_month_sin"] = np.sin(2 * np.pi * d.dt.month / 12)
        out["sale_month_cos"] = np.cos(2 * np.pi * d.dt.month / 12)

        # --- cleaned property attributes
        beds = X["bedrooms"].clip(upper=11).astype(float)
        beds = beds.where(~((X["bedrooms"] > 10) & (X["sqft_living"] < 2000)), 3)  # 33-bedroom typo
        out["bedrooms"] = beds
        out["bathrooms"] = X["bathrooms"]
        for c in ["sqft_living", "sqft_lot", "sqft_above", "sqft_living15", "sqft_lot15"]:
            out["log_" + c] = np.log1p(X[c])
        out["log_sqft_basement"] = np.log1p(X["sqft_basement"])
        out["has_basement"] = (X["sqft_basement"] > 0).astype(int)
        for c in ["floors", "waterfront", "view", "condition", "grade"]:
            out[c] = X[c]
        out["grade_sq"] = X["grade"] ** 2
        out["living_vs_neigh"] = X["sqft_living"] / X["sqft_living15"]
        out["lot_vs_neigh"] = np.log1p(X["sqft_lot"]) - np.log1p(X["sqft_lot15"])
        out["living_to_lot"] = X["sqft_living"] / X["sqft_lot"]
        out["bath_per_bed"] = X["bathrooms"] / beds.replace(0, 1)

        # --- age & renovation
        sale_year = d.dt.year
        out["age"] = sale_year - X["yr_built"]
        renovated = X["yr_renovated"] > 0
        out["renovated"] = renovated.astype(int)
        last_update = np.where(renovated, X["yr_renovated"], X["yr_built"])
        out["yrs_since_update"] = sale_year - last_update

        # --- geography
        out["lat"] = X["lat"]
        out["long"] = X["long"]
        for name, (la, lo) in LANDMARKS.items():
            out["dist_" + name] = haversine_km(X["lat"], X["long"], la, lo)
        for deg in self.rotations:
            t = np.radians(deg)
            out[f"rot{deg}_x"] = X["long"] * np.cos(t) + X["lat"] * np.sin(t)
            out[f"rot{deg}_y"] = X["lat"] * np.cos(t) - X["long"] * np.sin(t)
        out["zipcode"] = X["zipcode"].astype(str)
        return out


class NeighbourPriceEncoder(BaseEstimator, TransformerMixin):
    """Neighbourhood price level from the k nearest *training* sales.

    For each house it adds the mean log price-per-sqft and mean log price of
    its k nearest sold neighbours (haversine distance), plus the distance to
    the k-th neighbour (housing density). When fitting, a house never sees
    itself or any sale at the exact same coordinates (e.g. its own repeat
    sale), so the feature is leakage-free; the same rule is applied at
    prediction time for consistency.

    y must be log(price).
    """

    def __init__(self, ks=(5, 15, 50)):
        self.ks = ks

    def fit(self, X, y):
        self._fit_store(X, y)
        return self

    def _fit_store(self, X, y):
        y = np.asarray(y, dtype=float)
        self.coords_ = np.radians(X[["lat", "long"]].to_numpy())
        self.log_price_ = y
        self.log_ppsf_ = y - X["log_sqft_living"].to_numpy()
        self.tree_ = BallTree(self.coords_, metric="haversine")

    def _encode(self, X):
        q = np.radians(X[["lat", "long"]].to_numpy())
        kmax = max(self.ks)
        dist, idx = self.tree_.query(q, k=kmax + 20)
        out = X.copy()
        keep = dist > 1e-7  # drop self / same-location sales
        # take the first kmax kept neighbours for each row
        order = np.argsort(~keep, axis=1, kind="stable")
        idx = np.take_along_axis(idx, order, 1)[:, :kmax]
        dist = np.take_along_axis(dist, order, 1)[:, :kmax] * EARTH_R_KM
        for k in self.ks:
            out[f"nb{k}_log_ppsf"] = self.log_ppsf_[idx[:, :k]].mean(1)
            out[f"nb{k}_log_price"] = self.log_price_[idx[:, :k]].mean(1)
            out[f"nb{k}_dist_km"] = np.log(dist[:, k - 1] + 1e-3)
        out["nb5_ppsf_std"] = self.log_ppsf_[idx[:, :5]].std(1)
        return out

    def transform(self, X):
        return self._encode(X)

    def fit_transform(self, X, y=None, **fit_params):
        self._fit_store(X, y)
        return self._encode(X)


from sklearn.base import RegressorMixin, clone
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor


class WideDeepRegressor(BaseEstimator, RegressorMixin):
    """Wide & Deep network: a linear (wide) layer plus a deep MLP.

    Trained in two stages: the wide linear layer is fitted first (ridge),
    then the deep MLP learns the non-linear remainder (standardised
    residuals). Prediction = wide + deep. Several MLPs with different seeds
    can be averaged (n_seeds) to reduce variance.
    """

    def __init__(self, ridge_alpha=3.0, hidden_layer_sizes=(256, 128), alpha=1e-2,
                 learning_rate_init=1e-3, batch_size=128, max_iter=500,
                 n_iter_no_change=20, n_seeds=1, random_state=0):
        self.ridge_alpha = ridge_alpha
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.n_iter_no_change = n_iter_no_change
        self.n_seeds = n_seeds
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.wide_ = Ridge(alpha=self.ridge_alpha).fit(X, y)
        r = y - self.wide_.predict(X)
        self.r_mean_, self.r_std_ = r.mean(), r.std()
        rz = (r - self.r_mean_) / self.r_std_
        self.deep_ = [
            MLPRegressor(hidden_layer_sizes=self.hidden_layer_sizes, alpha=self.alpha,
                         learning_rate_init=self.learning_rate_init, batch_size=self.batch_size,
                         max_iter=self.max_iter, early_stopping=True, validation_fraction=0.1,
                         n_iter_no_change=self.n_iter_no_change,
                         random_state=self.random_state + s).fit(X, rz)
            for s in range(self.n_seeds)
        ]
        return self

    def predict(self, X):
        deep = np.mean([m.predict(X) for m in self.deep_], axis=0)
        return self.wide_.predict(X) + self.r_mean_ + self.r_std_ * deep



class LocationClusters(BaseEstimator, TransformerMixin):
    """Unsupervised location clusters learned from training coordinates only.

    method="kmeans": adds one-hot K-Means cluster membership (hard neighbourhoods).
    method="gmm":    adds Gaussian Mixture membership probabilities (soft neighbourhoods).
    Used in the model-experiments notebook to test whether clustering adds value.
    """

    def __init__(self, method="kmeans", k=30, random_state=0):
        self.method = method
        self.k = k
        self.random_state = random_state

    def fit(self, X, y=None):
        from sklearn.cluster import KMeans
        from sklearn.mixture import GaussianMixture
        C = X[["lat", "long"]].to_numpy()
        if self.method == "kmeans":
            self.model_ = KMeans(n_clusters=self.k, n_init=5, random_state=self.random_state).fit(C)
        else:
            self.model_ = GaussianMixture(n_components=self.k, covariance_type="full",
                                          random_state=self.random_state).fit(C)
        return self

    def transform(self, X):
        C = X[["lat", "long"]].to_numpy()
        out = X.copy()
        if self.method == "kmeans":
            lab = self.model_.predict(C)
            for j in range(self.k):
                out[f"km{j}"] = (lab == j).astype(float)
        else:
            P = self.model_.predict_proba(C)
            for j in range(self.k):
                out[f"gmm{j}"] = P[:, j]
        return out
