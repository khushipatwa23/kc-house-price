"""Report section 7.4: NN + residual boosting (gradient boosting trained on the NN's out-of-fold errors). (~3 min)

Run from the repository root:  python experiments/02_residual_boosting.py
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent          # repository root (housing_features.py lives there)
DATA = ROOT / "data" / "kc_house_data.csv"
import sys; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from housing_features import *
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector as sel
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_absolute_percentage_error as mape
from joblib import Parallel, delayed
df=pd.read_csv(DATA); X=df.drop(columns=['price']); y=df.price; g=df.id; ly=np.log(y)
cv=list(GroupKFold(5,shuffle=True,random_state=0).split(X,y,g))
def feats():
    return Pipeline([('fe',HouseFeatureBuilder()),('nb',NeighbourPriceEncoder()),
        ('ct',ColumnTransformer([('num',StandardScaler(),sel(dtype_include=np.number)),('zip',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['zipcode'])]))])
def fold(tr,te):
    Xtr,Xte=X.iloc[tr],X.iloc[te]; ytr=ly.iloc[tr].to_numpy()
    # honest out-of-fold NN predictions on the training part (inner 3 folds) for the booster to learn from
    inner=list(GroupKFold(3,shuffle=True,random_state=1).split(Xtr,ytr,g.iloc[tr]))
    oof=np.zeros(len(tr))
    for a,b in inner:
        f=feats(); A=f.fit_transform(Xtr.iloc[a],ytr[a])
        m=WideDeepRegressor(hidden_layer_sizes=(128,64),alpha=1.0,n_seeds=2).fit(A,ytr[a]); oof[b]=m.predict(f.transform(Xtr.iloc[b]))
    f=feats(); A=f.fit_transform(Xtr,ytr); Ate=f.transform(Xte)
    nn=WideDeepRegressor(hidden_layer_sizes=(128,64),alpha=1.0,n_seeds=5).fit(A,ytr); p_nn=nn.predict(Ate)
    out={'nn':p_nn}
    for lr,it in [(0.02,150),(0.02,400)]:
        gb=HistGradientBoostingRegressor(max_iter=it,learning_rate=lr,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=5,random_state=0)
        gb.fit(np.column_stack([A,oof]), ytr-oof)
        out[f'nn+res(lr{lr},{it})']=p_nn+gb.predict(np.column_stack([Ate,p_nn]))
    return te,out
t=time.time()
res=Parallel(n_jobs=2)(delayed(fold)(tr,te) for tr,te in cv)
keys=res[0][1].keys(); P={k:np.zeros(len(y)) for k in keys}
for te,o in res:
    for k in keys: P[k][te]=o[k]
for k in keys:
    p=np.exp(P[k]); print(f"{k:24s} R2={r2_score(y,p):.4f} MAPE={100*mape(y,p):.2f}%")
print(f"{time.time()-t:.0f}s")
