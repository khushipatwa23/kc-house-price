# King County House Price Estimator (Streamlit)

A website for the project's neural-network model (Wide & Deep NN, cross-validated R² 0.921, typical error 11%).

## Pages
- **Estimate a price:** enter a house's location, size, rooms and quality to get an estimated price, the range that 80% of similar past sales fell in, and a map.
- **Market insights:** an interactive price map, the location effect, prices by zipcode, property drivers and the market trend.
- **Model performance:** accuracy, model comparison, important inputs, and a test on newer sales.
- **About & limitations:** the problem statement, data and limitations.

## Run it
```bash
cd streamlit_app
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
The site opens at http://localhost:8501.

**Keep these files together:** `app.py`, `predictor.py`, `housing_features.py`, `house_price_model.joblib`, `house_price_model_meta.json`, `zip_defaults.csv`, `map_sample.csv`, `error_band.json`, `overfit.json` and the `figures/` folder.

**scikit-learn version:** the model was saved with scikit-learn 1.9.1, and loading it with a different version may fail or warn. `requirements.txt` pins that version. The model was built with Python 3.13.

## Deploy (free)
1. Put this folder in a GitHub repository.
2. Go to https://share.streamlit.io, sign in with GitHub, choose the repository and `app.py`, then deploy.

## Notes
- Prices are estimated at May 2014 – May 2015 market levels; the model was trained on those sales.
- The 80% range comes from the model's cross-validated errors: in 80% of held-out sales, the actual price was between 0.84× and 1.17× the prediction.
- Educational project; not a property valuation.
