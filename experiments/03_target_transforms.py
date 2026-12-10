"""Report section 7.4: log(price) vs price^0.25 vs sqrt(price) as the training target for the Wide & Deep NN. (~4 min)

Run from the repository root:  python experiments/03_target_transforms.py
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent          # repository root (housing_features.py lives there)
DATA = ROOT / "data" / "kc_house_data.csv"
import sys; sys.path.insert(0, str(ROOT))
import time, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from housing_features import *


class PowerNeighbourEncoder(NeighbourPriceEncoder):
    """NeighbourPriceEncoder for a target of price**p (converts back to log price internally)."""
    def __init__(self, ks=(5, 15, 50), target_power=None):
        super().__init__(ks=ks); self.target_power = target_power
    def _fit_store(self, X, y):
        y = np.asarray(y, dtype=float)
        if self.target_power: y = np.log(np.clip(y, 1e-9, None)) / self.target_power
        super()._fit_store(X, y)


def pow_quarter(y): return np.power(y, 0.25)
def inv_pow_quarter(z): return np.power(np.clip(z, 0, None), 4.0)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_absolute_percentage_error
from sklearn.compose import make_column_selector as sel
df=pd.read_csv(DATA); X=df.drop(columns=['price']); y=df.price; g=df.id
def make(func,inv,tp,n_seeds=1,**kw):
    ct=ColumnTransformer([('num',StandardScaler(),sel(dtype_include=np.number)),('zip',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['zipcode'])])
    m=WideDeepRegressor(hidden_layer_sizes=kw.pop('hl',(128,64)),alpha=kw.pop('alpha',1.0),n_seeds=n_seeds,**kw)
    return TransformedTargetRegressor(Pipeline([('fe',HouseFeatureBuilder()),('nb',PowerNeighbourEncoder(target_power=tp)),('ct',ct),('m',m)]),func=func,inverse_func=inv,check_inverse=False)
cv=list(GroupKFold(5,shuffle=True,random_state=0).split(X,y,g))
for name,(f,i,tp) in {'log':(np.log,np.exp,None),'price^0.25':(pow_quarter,inv_pow_quarter,0.25),'sqrt':(np.sqrt,np.square,0.5)}.items():
    for a in ([1.0,0.3] if name!='log' else [1.0]):
        oof=np.zeros(len(y)); t=time.time()
        for tr,te in cv:
            oof[te]=make(f,i,tp,alpha=a).fit(X.iloc[tr],y.iloc[tr]).predict(X.iloc[te])
        print(f"{name:11s} alpha={a}: R2={r2_score(y,oof):.4f}  MAPE={100*mean_absolute_percentage_error(y,oof):.2f}%  ({time.time()-t:.0f}s)",flush=True)
