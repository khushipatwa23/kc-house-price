"""Report section 8.2: the NN trained and tested on exactly the CatBoost notebook's grouped split (random_state=42). (~2 min)

Run from the repository root:  python experiments/04_catboost_split_head_to_head.py
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent          # repository root (housing_features.py lives there)
DATA = ROOT / "data" / "kc_house_data.csv"
import sys; sys.path.insert(0, str(ROOT))
import time, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from housing_features import *
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector as sel
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error, mean_absolute_percentage_error as mape
df=pd.read_csv(DATA); X=df.drop(columns=['price']); y=df.price; g=df.id
# reproduce her cell 27 split exactly
tv, te = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42).split(X, y, g))
tr_rel, va_rel = next(GroupShuffleSplit(n_splits=1, test_size=0.15/0.85, random_state=42).split(X.iloc[tv], y.iloc[tv], g.iloc[tv]))
tr, va = tv[tr_rel], tv[va_rel]
print("sizes", len(tr), len(va), len(te), "(hers: 15130 3242 3241)")
print("test mean price", round(y.iloc[te].mean()), "| val mean", round(y.iloc[va].mean()))
def nn():
    ct=ColumnTransformer([('num',StandardScaler(),sel(dtype_include=np.number)),('zip',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['zipcode'])])
    return TransformedTargetRegressor(Pipeline([('fe',HouseFeatureBuilder()),('nb',NeighbourPriceEncoder()),('ct',ct),
        ('m',WideDeepRegressor(hidden_layer_sizes=(128,64),alpha=1.0,n_seeds=5))]),func=np.log,inverse_func=np.exp)
def rep(name, idx, p):
    a=y.iloc[idx]; print(f"{name:48s} R2={r2_score(a,p):.4f} MAE=${mean_absolute_error(a,p):,.0f} RMSE=${root_mean_squared_error(a,p):,.0f} MAPE={100*mape(a,p):.2f}%")
m=nn().fit(X.iloc[tr], y.iloc[tr])          # same 70% training rows as her CatBoost
rep("NN trained on her 70% train -> her validation", va, m.predict(X.iloc[va]))
rep("NN trained on her 70% train -> her test", te, m.predict(X.iloc[te]))
print("Her CatBoost: validation R2 0.9075 MAE $59,771 | test R2 0.9336 MAE $58,449 RMSE $101,815")
