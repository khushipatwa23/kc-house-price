"""King County house price estimator (Wide & Deep neural network).

Run with:  streamlit run app.py
"""
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

import joblib

HERE = Path(__file__).parent

# ---------------------------------------------------------------- prediction helpers

MODEL_PATH = HERE / "house_price_model.joblib"
ZIP_PATH = HERE / "zip_defaults.csv"

# The model learned prices from May 2014 to May 2015 sales.
DATA_START = dt.date(2014, 5, 2)
DATA_END = dt.date(2015, 5, 27)
INPUT_COLUMNS = ["date", "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "waterfront",
                 "view", "condition", "grade", "sqft_above", "sqft_basement", "yr_built", "yr_renovated",
                 "zipcode", "lat", "long", "sqft_living15", "sqft_lot15"]


def load_model():
    return joblib.load(MODEL_PATH)


def load_zip_defaults():
    return pd.read_csv(ZIP_PATH).set_index("zipcode")


def build_input(house: dict, zip_defaults: pd.DataFrame) -> pd.DataFrame:
    """Turn the form values into the raw columns the model expects.

    Missing neighbourhood values (lat/long, neighbours' sizes) fall back to the
    zipcode's typical values. sqft_above is derived from living area minus basement.
    """
    z = zip_defaults.loc[int(house["zipcode"])]
    sale_date = house.get("sale_date") or DATA_END
    sqft_living = float(house["sqft_living"])
    sqft_basement = float(min(house.get("sqft_basement", 0), sqft_living))
    row = {
        "date": pd.Timestamp(sale_date).strftime("%Y%m%dT000000"),
        "bedrooms": int(house["bedrooms"]),
        "bathrooms": float(house["bathrooms"]),
        "sqft_living": sqft_living,
        "sqft_lot": float(house["sqft_lot"]),
        "floors": float(house["floors"]),
        "waterfront": int(bool(house.get("waterfront", 0))),
        "view": int(house.get("view", 0)),
        "condition": int(house.get("condition", 3)),
        "grade": int(house.get("grade", 7)),
        "sqft_above": sqft_living - sqft_basement,
        "sqft_basement": sqft_basement,
        "yr_built": int(house["yr_built"]),
        "yr_renovated": int(house.get("yr_renovated") or 0),
        "zipcode": int(house["zipcode"]),
        "lat": float(house.get("lat") or z["lat"]),
        "long": float(house.get("long") or z["long"]),
        "sqft_living15": float(house.get("sqft_living15") or z["sqft_living15"]),
        "sqft_lot15": float(house.get("sqft_lot15") or z["sqft_lot15"]),
    }
    return pd.DataFrame([row])[INPUT_COLUMNS]


# 80% range from the model's cross-validated errors: in 80% of held-out sales the
# actual price was between 0.843x and 1.174x the prediction (error_band.json).
BAND_LOW, BAND_HIGH = 0.843, 1.174


def predict_price(model, X: pd.DataFrame):
    price = float(model.predict(X)[0])
    return price, price * BAND_LOW, price * BAND_HIGH


def validate(house: dict) -> list:
    """Return a list of warnings for unusual inputs (prediction still runs)."""
    w = []
    if house["sqft_living"] > 8000:
        w.append("Living area above 8,000 sq ft is rare in the training data; the estimate is less reliable.")
    if house.get("sqft_basement", 0) > house["sqft_living"]:
        w.append("Basement area is larger than total living area; it was capped at the living area.")
    if house.get("yr_renovated") and house["yr_renovated"] < house["yr_built"]:
        w.append("Renovation year is before the build year.")
    if house["grade"] >= 12 or house.get("waterfront"):
        w.append("Luxury and waterfront homes are rare in the data; expect a wider error range.")
    if house["bedrooms"] > 8:
        w.append("More than 8 bedrooms is very rare in the data.")
    return w


def fallback_estimate(house: dict, zip_defaults: pd.DataFrame) -> float:
    """Backup used only if the neural network cannot be loaded: zipcode median price per sq ft x living area.
    Much less accurate than the model (it ignores quality, age, view, etc.)."""
    return float(zip_defaults.loc[int(house["zipcode"]), "median_ppsf"] * float(house["sqft_living"]))

FIG = HERE / "figures"
META = json.loads((HERE / "house_price_model_meta.json").read_text())

st.set_page_config(page_title="King County House Price Estimator", page_icon="🏠", layout="wide")


@st.cache_resource
def get_model():
    """Load the neural network once. Returns (model, error message or None)."""
    try:
        return load_model(), None
    except Exception as e:  # e.g. scikit-learn version mismatch on the server
        return None, f"{type(e).__name__}: {e}"


@st.cache_data
def get_zips():
    return load_zip_defaults()


@st.cache_data
def get_map_sample():
    return pd.read_csv(HERE / "map_sample.csv")


def money(x):
    return f"${x:,.0f}"


def fig(name, caption=None):
    matches = sorted(FIG.glob(f"*_{name}.png"))
    if matches:
        st.image(str(matches[0]), caption=caption)


zips = get_zips()

st.sidebar.title("🏠 House Price Estimator")
st.sidebar.caption("King County, Washington (Seattle area)")
page = st.sidebar.radio("Go to", ["Estimate a price", "Market insights", "Model performance", "About & limitations"])
st.sidebar.divider()
st.sidebar.metric("Accuracy on unseen houses (R²)", f"{META['cv_R2']:.3f}")
st.sidebar.metric("Typical error", f"{META['cv_MAPE_pct']:.1f}% of price")
st.sidebar.caption("Wide & Deep neural network trained on 21,613 sales, May 2014 – May 2015.")

# ---------------------------------------------------------------- estimate
if page == "Estimate a price":
    st.title("Estimate a house price")
    st.write("Describe the house and its location. The model returns an estimated sale price and the range "
             "in which 80% of similar past sales fell.")

    st.subheader("Location")
    c1, c2 = st.columns([2, 1])
    zip_labels = {z: f"{z}  ·  median price {money(r.median_price)}  ·  {int(r.sales)} sales"
                  for z, r in zips.sort_index().iterrows()}
    zipcode = c1.selectbox("Zipcode", list(zip_labels), index=list(zip_labels).index(98115),
                           format_func=lambda z: zip_labels[z])
    sale_date = c2.date_input("Sale date", value=DATA_END, min_value=DATA_START, max_value=DATA_END,
                              help="The model only knows prices from May 2014 to May 2015.")
    with st.expander("Exact location (optional, improves accuracy)"):
        l1, l2 = st.columns(2)
        lat = l1.number_input("Latitude", value=float(zips.loc[zipcode, "lat"]), min_value=47.15,
                              max_value=47.78, step=0.001, format="%.4f", key=f"lat_{zipcode}")
        lon = l2.number_input("Longitude", value=float(zips.loc[zipcode, "long"]), min_value=-122.52,
                              max_value=-121.31, step=0.001, format="%.4f", key=f"lon_{zipcode}")
        st.caption("Defaults to the centre of the zipcode.")

    with st.form("house"):
        st.subheader("Size and rooms")
        c1, c2, c3, c4 = st.columns(4)
        sqft_living = c1.number_input("Living area (sq ft)", 300, 14000, 1800, step=50)
        sqft_basement = c2.number_input("Of which basement (sq ft)", 0, 5000, 0, step=50)
        sqft_lot = c3.number_input("Lot size (sq ft)", 500, 1_700_000, 6000, step=100)
        floors = c4.selectbox("Floors", [1.0, 1.5, 2.0, 2.5, 3.0, 3.5], index=0)
        c1, c2, c3, c4 = st.columns(4)
        bedrooms = c1.number_input("Bedrooms", 0, 11, 3)
        bathrooms = c2.number_input("Bathrooms", 0.0, 8.0, 2.0, step=0.25)
        yr_built = c3.number_input("Year built", 1900, 2015, 1970)
        yr_renovated = c4.number_input("Year renovated (0 = never)", 0, 2015, 0)

        st.subheader("Quality")
        c1, c2, c3, c4 = st.columns(4)
        grade = c1.slider("Construction grade", 1, 13, 7, help="King County scale: 7 = average, 11+ = luxury")
        condition = c2.slider("Condition", 1, 5, 3, help="1 = poor, 3 = average, 5 = very good")
        view = c3.slider("View rating", 0, 4, 0, help="0 = no view, 4 = excellent")
        waterfront = c4.checkbox("Waterfront")

        with st.expander("Neighbouring homes (optional)"):
            n1, n2 = st.columns(2)
            sqft_living15 = n1.number_input("Average living area of the 15 nearest homes", 0, 7000,
                                            int(zips.loc[zipcode, "sqft_living15"]), step=50,
                                            key=f"l15_{zipcode}")
            sqft_lot15 = n2.number_input("Average lot size of the 15 nearest homes", 0, 900_000,
                                         int(zips.loc[zipcode, "sqft_lot15"]), step=100,
                                         key=f"lot15_{zipcode}")
            st.caption("Defaults to the zipcode's typical values.")

        submitted = st.form_submit_button("Estimate price", type="primary")

    if submitted:
        house = dict(zipcode=zipcode, sale_date=sale_date, lat=lat, long=lon, sqft_living=sqft_living,
                     sqft_basement=sqft_basement, sqft_lot=sqft_lot, floors=floors, bedrooms=bedrooms,
                     bathrooms=bathrooms, yr_built=yr_built, yr_renovated=yr_renovated, grade=grade,
                     condition=condition, view=view, waterfront=waterfront,
                     sqft_living15=sqft_living15, sqft_lot15=sqft_lot15)
        X = build_input(house, zips)
        model, load_error = get_model()
        zrow = zips.loc[zipcode]
        if model is None:
            st.error("The neural-network model could not be loaded, so this is a simple backup estimate "
                     "(zipcode median price per sq ft x living area). It ignores quality, age and view. "
                     f"Details: {load_error}")
            price = fallback_estimate(house, zips)
            low, high = price * 0.75, price * 1.25
        else:
            try:
                price, low, high = predict_price(model, X)
            except Exception as e:
                st.error(f"Prediction failed ({type(e).__name__}); showing the backup estimate instead.")
                price = fallback_estimate(house, zips)
                low, high = price * 0.75, price * 1.25

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Estimated price", money(price))
        m2.metric("Likely range (80%)", f"${low/1000:,.0f}k – ${high/1000:,.0f}k")
        m3.metric("Price per sq ft", money(price / sqft_living),
                  delta=f"{price / sqft_living - zrow.median_ppsf:+,.0f} vs zipcode median", delta_color="off")
        for w in validate(house):
            st.warning(w)
        st.caption(f"Estimate at {sale_date:%B %Y} market prices. Zipcode {zipcode} median sale price: "
                   f"{money(zrow.median_price)}.")

        st.pydeck_chart(pdk.Deck(
            map_style=None,
            initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=12),
            layers=[pdk.Layer("ScatterplotLayer", data=pd.DataFrame({"lat": [lat], "lon": [lon]}),
                              get_position="[lon, lat]", get_radius=120, get_fill_color=[244, 114, 48, 220])]))

        with st.expander("Inputs sent to the model"):
            st.dataframe(X.T.rename(columns={0: "value"}))

# ---------------------------------------------------------------- insights
elif page == "Market insights":
    st.title("Market insights")
    st.write("What drives house prices in King County, based on 21,613 sales from May 2014 to May 2015.")

    st.subheader("Where housing is expensive")
    sample = get_map_sample()
    ppsf = sample.price / sample.sqft_living
    t = ((np.log(ppsf) - np.log(120)) / (np.log(600) - np.log(120))).clip(0, 1)
    light, dark = np.array([204, 227, 253]), np.array([14, 61, 126])
    cols = (light[None, :] * (1 - t.to_numpy()[:, None]) + dark[None, :] * t.to_numpy()[:, None]).astype(int)
    sample = sample.assign(r=cols[:, 0], g=cols[:, 1], b=cols[:, 2], ppsf=ppsf.round(0))
    st.pydeck_chart(pdk.Deck(
        map_style=None,
        initial_view_state=pdk.ViewState(latitude=47.53, longitude=-122.1, zoom=8.6),
        tooltip={"text": "${price}\n${ppsf} per sq ft\nzip {zipcode}"},
        layers=[pdk.Layer("ScatterplotLayer", data=sample, get_position="[long, lat]", get_radius=180,
                          get_fill_color="[r, g, b, 190]", pickable=True)]))
    st.caption("6,000 sampled sales; darker = higher price per sq ft. Hover for details.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Location halves the error.** Without any location information the model explains 75% of "
                    "price variation; with location, 92%.")
        fig("location_ablation")
    with c2:
        st.markdown("**Zipcode matters as much as size.** Zipcode alone explains 53% of price variation; "
                    "living area alone 46%.")
        fig("zipcode_ppsf")

    st.subheader("Prices by zipcode")
    zt = zips.sort_values("median_price", ascending=False)[["median_price", "median_ppsf", "sales"]]
    zt.columns = ["Median price ($)", "Median $ per sq ft", "Sales"]
    st.dataframe(zt.style.format({"Median price ($)": "{:,.0f}", "Median $ per sq ft": "{:,.0f}"}),
                 height=320)

    st.subheader("Property features")
    fig("property_vs_price")
    st.subheader("The market moved during the year")
    fig("monthly_market")
    with st.expander("More charts: distributions, correlations, PCA"):
        for n in ["price_distribution", "feature_distributions", "discrete_feature_counts",
                  "correlation_heatmap", "price_map", "pca", "engineered_feature_correlation"]:
            fig(n)

# ---------------------------------------------------------------- performance
elif page == "Model performance":
    st.title("Model performance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test R² (unseen houses)", f"{META['cv_R2']:.3f}", help="Average over 5 test folds, split by property: no house is in both training and test")
    c2.metric("Average error (MAE)", money(META["cv_MAE_usd"]))
    c3.metric("Average % error (MAPE)", f"{META['cv_MAPE_pct']:.1f}%")
    c4.metric("R² on future sales", f"{META['time_test_R2']:.3f}", help="Trained up to Feb 2015, tested on Mar–May 2015")

    st.subheader("Is it overfitting? Training vs unseen-test accuracy")
    OF = json.loads((HERE / "overfit.json").read_text())
    st.dataframe(pd.DataFrame(OF["table"]), hide_index=True)
    st.markdown(OF["text"])
    fig("overfitting_train_vs_test")

    st.subheader("All course models compared (same features, same validation strategy)")
    st.markdown("Each model's hyperparameters were chosen by **5-fold grouped cross-validation on 85% of the data**. "
                "The chosen configuration was then scored **once on a locked 15% test set** that was never used for "
                "selection or tuning.")
    cm = pd.read_csv(HERE / "course_models.csv")
    cm = cm[["model", "chosen configuration", "best CV R² (dev)", "TEST R²", "TEST MAE", "TEST MAPE %",
             "overfit gap (train − test R²)"]].rename(columns={
        "model": "Model", "chosen configuration": "Chosen configuration", "best CV R² (dev)": "Best CV R²",
        "TEST R²": "Locked-test R²", "TEST MAE": "Test MAE ($)", "TEST MAPE %": "Test MAPE %",
        "overfit gap (train − test R²)": "Train − test gap"})
    st.dataframe(cm.style.format({"Best CV R²": "{:.4f}", "Locked-test R²": "{:.4f}", "Test MAE ($)": "{:,.0f}",
                                  "Test MAPE %": "{:.2f}", "Train − test gap": "{:+.3f}"}), hide_index=True)
    fig("course_model_comparison")
    st.markdown("**Key observations:** the neural network is best on both the CV and the locked test. Polynomial "
                "regression is a close second, showing that most of the remaining signal is in feature "
                "interactions. The linear models (OLS, Ridge, Lasso, Bayesian Ridge) are stable at about 0.91. Tree "
                "models overfit heavily: Random Forest's train–test gap is 0.11. K-Means, GMM and PCA features did "
                "not improve any model.")

    st.subheader("Residual analysis (final model, locked test set)")
    fig("residual_analysis")
    st.caption("Residuals are centred on zero and roughly symmetric on the log scale. 60% of test houses are "
               "priced within ±10% and 87% within ±20%. The largest errors are scattered, not concentrated in one area.")

    with st.expander("Other experiments: stacking, boosting, SVR, Extra Trees (5 grouped test folds)"):
      comp = pd.DataFrame([
        ["Wide & Deep neural network (final)", 0.9215, 11.01],
        ["NN + residual boosting", 0.9219, 10.95],
        ["Stacked NN 80% + gradient boosting 20%", 0.9211, 10.92],
        ["Linear (Ridge)", 0.9092, 11.81],
        ["Plain MLP", 0.9080, 11.38],
        ["NN with PCA inputs", 0.9072, 11.50],
        ["Gradient boosting (HistGB)", 0.9025, 11.32],
        ["Extra Trees", 0.8892, 11.51],
        ["SVR", 0.8812, 11.19],
        ["Random Forest", 0.8769, 11.83],
      ], columns=["Model", "Test R²", "Test MAPE %"])
      st.dataframe(comp, hide_index=True)
      st.caption("On an identical train/test split, a separately tuned CatBoost model and this network were tied "
                 "(each won one of the two evaluation sets by about 0.005 R²).")
      fig("model_comparison")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Most important inputs")
        fig("permutation_importance")
    with c2:
        st.subheader("How it does on newer sales")
        fig("time_test_diagnostics")

    st.subheader("How the model works")
    st.markdown("""
1. **Features:** cleaned property attributes, age and renovation, sale date, distances to Seattle, Bellevue,
   Redmond and the airport, rotated coordinates, zipcode, and prices of the nearest comparable sales.
2. **Network:** a *Wide & Deep* model. A linear layer captures the main effects and a two-layer neural network
   (128 → 64 ReLU units, L2 weight decay, early stopping) learns the interactions. Five networks with different
   random starts are averaged.
3. **Target:** log of price, so the model minimises percentage error.
4. **Validation:** 5-fold cross-validation grouped by house (repeat sales never split across folds), plus a
   time-ordered test on the most recent months.
""")

# ---------------------------------------------------------------- about
else:
    st.title("About & limitations")
    st.markdown("""
**Problem statement.** Build a regression model that estimates housing prices from geographic, neighbourhood and
property attributes; investigate the influence of location; identify the important predictors; and discuss the
limits of using historical data in changing markets.

**Data.** 21,613 house sales in King County, Washington, May 2014 – May 2015
([Kaggle](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction), CC0 public domain).

### Limitations
- **Prices are 2014–15 prices.** The model cannot know today's market. Even within that one year, price per
  sq ft moved 11%, and a model trained on 2014 data under-priced spring-2015 homes by about 10%.
- **Retrain regularly.** In a changing market, use recent sales and check accuracy on the newest month.
- **No demographic or economic data** (schools, income, crime, interest rates). Location features stand in for
  them only partly.
- **Rare homes are harder.** Luxury, waterfront and very large homes have few sales to learn from, so their
  estimates are less reliable.
- **Assessor ratings are coarse.** Grade, condition and view may be out of date; interior quality isn't captured.

### Intended use
An educational tool showing how location, size and quality drive King County house prices in 2014–15. It suits
exploring "what if" questions (for example, how much a better grade or a different zipcode changes the price). It must
not be used to value, buy, sell, lend against or insure a real property.

### Ethical considerations
- **Location can stand in for protected characteristics.** Zipcode and neighbourhood prices partly reflect historical
  patterns such as redlining and segregation. A model that learns them can reproduce past inequalities, so it
  should never be used for lending or insurance decisions.
- **Privacy:** the data contains real home coordinates and sale prices. They are public record and published under
  CC0, but the app shows only a sample on the map and stores nothing that users enter.
- **Over-trust:** every estimate is shown with its 80% range, and warnings appear for unusual homes, so a
  single number isn't mistaken for a precise valuation.

*This estimate is for educational purposes and is not a property valuation.*
""")
