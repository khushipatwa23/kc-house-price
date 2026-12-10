# House Price Estimation — King County, USA (AIT511 Project II, Problem 4.2)

A regression model that estimates house sale prices from geographic, neighbourhood and property attributes. The project studies how location influences price, identifies the important predictors, and discusses the limits of using historical sales in a changing market.

- **Live app:** https://kc-house-price.streamlit.app/
- **Final model:** Wide & Deep neural network (linear "wide" layer + 2-layer MLP, 5-seed ensemble), trained on log(price)
- **Accuracy on unseen houses:** R² 0.921 on 5 grouped test folds, R² 0.925 on a locked test set, 11% typical error

## Dataset
- **Source:** [House Sales in King County, USA](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction) (Kaggle, CC0: Public Domain)
- 21,613 sales from May 2014 to May 2015, with 21 columns; the target is `price` (USD)
- A copy is included as `data/kc_house_data.csv`. CC0 permits redistribution. To obtain it yourself, download it from the Kaggle link above and place it in `data/`.
- **No additional datasets were used.** The only external values are the coordinates of four public landmarks (downtown Seattle, downtown Bellevue, SeaTac airport and Microsoft's Redmond campus), used for the distance features in `housing_features.py`.

## Repository structure
```
app.py                      Streamlit app (4 pages: estimate, insights, performance, about)
predictor.py                input handling, prediction, price range and fallback estimate for the app
housing_features.py         feature engineering + model classes (needed to load the saved model)
house_price_model.joblib    saved final pipeline (preprocessing + Wide & Deep NN), trained on all data
house_price_model_meta.json model metadata and accuracy
zip_defaults.csv, map_sample.csv, error_band.json, overfit.json, figures/   data used by the app
requirements.txt            Python packages
data/kc_house_data.csv      dataset
notebooks/
  King_County_House_Price_NN.ipynb   EDA, data checks, feature engineering, PCA, NN tuning, overfitting,
                                     location ablation, changing-market test, importance, final model
  Model_Experiments.ipynb            all course models (OLS, Polynomial, Ridge, Lasso, Bayesian Ridge,
                                     Decision Tree, Bagging, Random Forest, Gradient Boosting, NN),
                                     K-Means / GMM / PCA features, locked-test comparison, residuals
  CatBoost_XGBoost_Baselines.ipynb   first baselines (Linear, Random Forest, XGBoost, CatBoost) on
                                     random and grouped splits (run on Kaggle)
experiments/                scripts for the extra analyses in the report (stacking, residual boosting,
                            target transforms, CatBoost head-to-head, split sensitivity, overfitting,
                            error band, CatBoost on our folds)
```

## Setup
Python 3.13 is recommended, because the saved model was built with scikit-learn 1.9.1 on Python 3.13.
```bash
git clone https://github.com/khushipatwa23/kc-house-price.git
cd kc-house-price
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run the app locally
```bash
streamlit run app.py
```
Then open http://localhost:8501.

## Re-run the analysis
```bash
pip install jupyter
jupyter notebook notebooks/King_County_House_Price_NN.ipynb   # ~15 min; also re-saves house_price_model.joblib
jupyter notebook notebooks/Model_Experiments.ipynb            # ~25 min
python experiments/04_catboost_split_head_to_head.py          # any script in experiments/, run from the repo root
```
`experiments/catboost_compare.py` and `notebooks/CatBoost_XGBoost_Baselines.ipynb` also need `pip install catboost xgboost`.

## Evaluation design (no leakage)
- Every split is grouped by house `id`, so repeat sales never appear in both training and test.
- All preprocessing (feature building, neighbour-price features, scaling, encoding) is fitted inside each training fold through a scikit-learn pipeline.
- Models are selected by 5-fold grouped cross-validation on the development set. The locked 15% test set is used only once, for the final scores.

## Note
The estimates reflect 2014–15 King County prices and are for educational purposes only; they are not property valuations.
