"""Report section 10.1 / Streamlit app: 80% price range from out-of-fold errors. (~1 min)

Run from the repository root:  python experiments/07_error_band.py
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent          # repository root (housing_features.py lives there)
DATA = ROOT / "data" / "kc_house_data.csv"
import sys; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, warnings, json
warnings.filterwarnings('ignore')
from housing_features import *
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector as sel
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GroupKFold
df=pd.read_csv(DATA); X=df.drop(columns=['price']); y=df.price; g=df.id
oof=np.zeros(len(y))
for tr,te in GroupKFold(5,shuffle=True,random_state=0).split(X,y,g):
    ct=ColumnTransformer([('num',StandardScaler(),sel(dtype_include=np.number)),('zip',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['zipcode'])])
    m=TransformedTargetRegressor(Pipeline([('fe',HouseFeatureBuilder()),('nb',NeighbourPriceEncoder()),('ct',ct),('m',WideDeepRegressor(hidden_layer_sizes=(128,64),alpha=1.0,n_seeds=5))]),func=np.log,inverse_func=np.exp)
    oof[te]=m.fit(X.iloc[tr],y.iloc[tr]).predict(X.iloc[te])
ratio=y/oof
q=np.quantile(ratio,[0.1,0.9]); print("actual/predicted 10th-90th pct:",q.round(3), "median abs pct err", np.median(abs(ratio-1)).round(3))
json.dump({"ratio_p10":float(q[0]),"ratio_p90":float(q[1])},open(ROOT / 'error_band.json','w'))
