"""Report section 9.1: training vs unseen-test R² (5 grouped test folds, CatBoost's split, future sales). (~5 min)

Run from the repository root:  python experiments/06_overfitting_check.py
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
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import r2_score, mean_absolute_percentage_error as mape
from joblib import Parallel, delayed
df=pd.read_csv(DATA); X=df.drop(columns=['price']); y=df.price; g=df.id
def make(m):
    ct=ColumnTransformer([('num',StandardScaler(),sel(dtype_include=np.number)),('zip',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['zipcode'])])
    return TransformedTargetRegressor(Pipeline([('fe',HouseFeatureBuilder()),('nb',NeighbourPriceEncoder()),('ct',ct),('m',m)]),func=np.log,inverse_func=np.exp)
MODELS={'Neural network':lambda: make(WideDeepRegressor(hidden_layer_sizes=(128,64),alpha=1.0,n_seeds=5)),
        'Gradient boosting':lambda: make(HistGradientBoostingRegressor(max_iter=2000,learning_rate=0.03,max_leaf_nodes=31,min_samples_leaf=20,l2_regularization=1.0,early_stopping=True,random_state=0))}
def run(name,tr,te,tag):
    m=MODELS[name]().fit(X.iloc[tr],y.iloc[tr])
    ptr,pte=m.predict(X.iloc[tr]),m.predict(X.iloc[te])
    return dict(model=name,split=tag,train_R2=r2_score(y.iloc[tr],ptr),test_R2=r2_score(y.iloc[te],pte),
                train_MAPE=100*mape(y.iloc[tr],ptr),test_MAPE=100*mape(y.iloc[te],pte))
jobs=[]
for i,(tr,te) in enumerate(GroupKFold(5,shuffle=True,random_state=0).split(X,y,g)):
    for n in MODELS: jobs.append((n,tr,te,f'fold{i+1}'))
tv,te=next(GroupShuffleSplit(1,test_size=0.15,random_state=42).split(X,y,g))
for n in MODELS: jobs.append((n,tv,te,'her split (unseen 15%)'))
d=pd.to_datetime(df.date.str[:8]); tr=np.where(d<'2015-03-01')[0]; te2=np.where(d>='2015-03-01')[0]
for n in MODELS: jobs.append((n,tr,te2,'future sales Mar-May 2015'))
R=pd.DataFrame(Parallel(n_jobs=2)(delayed(run)(*j) for j in jobs))
R['gap_R2']=R.train_R2-R.test_R2
pd.set_option('display.width',200)
print(R.round(4).to_string(index=False))
cv=R[R.split.str.startswith('fold')].groupby('model')[['train_R2','test_R2','gap_R2','train_MAPE','test_MAPE']].mean()
print('\n5-fold averages:\n',cv.round(4).to_string())
R.to_csv(ROOT / 'experiments' / 'overfit_results.csv', index=False)
