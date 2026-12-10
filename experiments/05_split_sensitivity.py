"""Report section 8.3: test R² of the NN and gradient boosting on 21 random grouped 85/15 test splits. (~6 min)

Run from the repository root:  python experiments/05_split_sensitivity.py
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent          # repository root (housing_features.py lives there)
DATA = ROOT / "data" / "kc_house_data.csv"
import sys; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from housing_features import *
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector as sel
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score
from joblib import Parallel, delayed
df=pd.read_csv(DATA); X=df.drop(columns=['price']); y=df.price; g=df.id
def make(m, ohe=True):
    ct=ColumnTransformer([('num',StandardScaler(),sel(dtype_include=np.number))]+([('zip',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['zipcode'])] if ohe else []))
    return TransformedTargetRegressor(Pipeline([('fe',HouseFeatureBuilder()),('nb',NeighbourPriceEncoder()),('ct',ct),('m',m)]),func=np.log,inverse_func=np.exp)
def one(seed):
    tr,te=next(GroupShuffleSplit(1,test_size=0.15,random_state=seed).split(X,y,g))
    nn=make(WideDeepRegressor(hidden_layer_sizes=(128,64),alpha=1.0)).fit(X.iloc[tr],y.iloc[tr])
    gb=make(HistGradientBoostingRegressor(max_iter=2000,learning_rate=0.03,max_leaf_nodes=31,min_samples_leaf=20,l2_regularization=1.0,early_stopping=True,random_state=0)).fit(X.iloc[tr],y.iloc[tr])
    return seed, r2_score(y.iloc[te],nn.predict(X.iloc[te])), r2_score(y.iloc[te],gb.predict(X.iloc[te]))
res=pd.DataFrame(Parallel(n_jobs=2)(delayed(one)(s) for s in list(range(20))+[42]),columns=['seed','NN','GradBoost'])
print(res.round(4).to_string(index=False))
for c in ['NN','GradBoost']:
    v=res[c]; print(f"{c}: min {v.min():.4f} max {v.max():.4f} mean {v.mean():.4f} sd {v.std():.4f}")
her=res.loc[res.seed==42] if 42 in res.seed.values else None
nn42=res.query('seed==42')
for c in ['NN','GradBoost']:
    pass
print("seed 42 (her test split):", res[res.seed==42].round(4).to_dict('records'))
print("rank of seed-42 NN score among 21 splits:", int((res.NN < res.loc[res.seed==42,'NN'].iloc[0]).sum())+1, "of 21" if 42 in res.seed.values else "")
