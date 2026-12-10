"""Report section 7.4: SVR, Extra Trees, Random Forest, gradient boosting vs the Wide & Deep NN,
plus stacked ensembles and weighted blends, on the same 5 grouped test folds. (~10 min)

Run from the repository root:  python experiments/01_other_models_and_stacking.py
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
from sklearn.svm import SVR
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_absolute_percentage_error as mape
df=pd.read_csv(DATA); X=df.drop(columns=['price']); y=df.price; g=df.id
cv=list(GroupKFold(5,shuffle=True,random_state=0).split(X,y,g))
def make(m, zip_ohe=True):
    ct=ColumnTransformer([('num',StandardScaler(),sel(dtype_include=np.number))]+([('zip',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['zipcode'])] if zip_ohe else []))
    return TransformedTargetRegressor(Pipeline([('fe',HouseFeatureBuilder()),('nb',NeighbourPriceEncoder()),('ct',ct),('m',m)]),func=np.log,inverse_func=np.exp)
models={'NN':lambda: make(WideDeepRegressor(hidden_layer_sizes=(128,64),alpha=1.0,n_seeds=5)),
        'SVR':lambda: make(SVR(C=1.0,epsilon=0.05,gamma='scale',cache_size=1000)),
        'HistGB':lambda: make(HistGradientBoostingRegressor(max_iter=2000,learning_rate=0.03,max_leaf_nodes=31,min_samples_leaf=20,l2_regularization=1.0,early_stopping=True,random_state=0)),
        'RandomForest':lambda: make(RandomForestRegressor(n_estimators=400,max_features=0.33,min_samples_leaf=2,n_jobs=2,random_state=0),zip_ohe=False),
        'ExtraTrees':lambda: make(ExtraTreesRegressor(n_estimators=300,max_features=0.4,min_samples_leaf=2,n_jobs=2,random_state=0),zip_ohe=False)}
oof={k:np.zeros(len(y)) for k in models}
for f,(tr,te) in enumerate(cv):
    for k,mk in models.items():
        t=time.time(); oof[k][te]=mk().fit(X.iloc[tr],y.iloc[tr]).predict(X.iloc[te]); print(f,k,f"{time.time()-t:.0f}s",flush=True)
L={k:np.log(np.clip(v,1e3,None)) for k,v in oof.items()}
def rep(n,p): print(f"{n:34s} R2={r2_score(y,p):.4f} MAPE={100*mape(y,p):.2f}%",flush=True)
for k in models: rep(k,oof[k])
# stacking: linear meta-model on out-of-fold log predictions, itself cross-validated
for combo in [['NN','SVR'],['NN','HistGB'],['NN','SVR','HistGB'],['NN','SVR','HistGB','ExtraTrees']]:
    M=np.column_stack([L[k] for k in combo]); p=np.zeros(len(y))
    for tr,te in cv: p[te]=np.exp(LinearRegression().fit(M[tr],np.log(y.iloc[tr])).predict(M[te]))
    w=LinearRegression().fit(M,np.log(y)).coef_
    rep('stack '+'+'.join(combo)+' w='+','.join(f'{x:.2f}' for x in w),p)
for w in [0.6,0.7,0.8]:
    rep(f'blend NN {w:.0%} + HistGB {1-w:.0%}', np.exp(w*L['NN']+(1-w)*L['HistGB']))
rep('average NN + RandomForest', np.exp((L['NN']+L['RandomForest'])/2))
