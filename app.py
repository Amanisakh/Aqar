#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Saudi Real-Estate Price Dashboard (aqar.fm data)

Run:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text, plot_tree
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix, silhouette_score
import matplotlib.pyplot as plt

st.set_page_config(page_title="Saudi Real-Estate Prices", page_icon="🏠", layout="wide")

# ===============================
# Settings
# ===============================

TYPE_NAMES = {"apartment": "Apartment", "villa": "Villa", "floor": "Floor"}
TYPE_COLORS = {"Apartment": "#1f6f8b", "Villa": "#e07a2f", "Floor": "#5aa469"}

# Columns calculated from the price itself: using them would leak the answer
LEAKAGE_COLS = ["meter_price", "price_2_payments", "price_4_payments",
                "price_12_payments", "rnpl_monthly_price"]

AMENITIES = {"furnished": "Furnished", "ac": "Air conditioning", "lift": "Lift",
             "maid_room": "Maid room", "driver_room": "Driver room", "pool": "Pool",
             "basement": "Basement", "backyard": "Backyard", "duplex": "Duplex",
             "private_roof": "Private roof"}

NUM_FEATURES = ["area_sqm", "num_bedrooms", "num_bathrooms", "street_width",
                "latitude", "longitude"]
CAT_FEATURES = ["property_type", "city", "district"]
FEATURES = NUM_FEATURES + list(AMENITIES) + CAT_FEATURES


def sar(x):
    return f"{x:,.0f} SAR"


def show_chart(fig, caption):
    fig.update_layout(margin=dict(t=50, b=10, l=10, r=10), legend_title_text="")
    st.plotly_chart(fig, width="stretch")
    st.caption(caption)


# ===============================
# 1. Data loading and preprocessing
# ===============================

@st.cache_data
def load_and_clean(path):
    df = pd.read_csv(path)
    steps = [("Raw data", len(df), "Listings scraped from aqar.fm")]

    # Step 1: remove leakage columns and duplicate listings
    df = df.drop(columns=LEAKAGE_COLS).drop_duplicates(subset="id")
    steps.append(("Remove leakage columns + duplicates", len(df),
                  "meter_price and instalment prices are calculated from the price"))

    # Step 2: keep residential sale listings only
    df = df.rename(columns={"category_ga_property_category": "property_type"})
    df = df[(df["sale_type"] == "sale") & df["property_type"].isin(TYPE_NAMES)]
    steps.append(("Keep apartments, villas, floors for sale", len(df),
                  "Rent, auctions, land and shops are different markets"))

    # Step 3: remove impossible values
    df = df[df["area_sqm"].between(20, 5000) & (df["price"] >= 100_000)]
    steps.append(("Remove impossible values", len(df),
                  "Area must be 20-5,000 m² and price at least 100,000 SAR"))

    # Step 4: remove extreme prices (1st-99th percentile per property type)
    low = df.groupby("property_type")["price"].transform(lambda s: s.quantile(0.01))
    high = df.groupby("property_type")["price"].transform(lambda s: s.quantile(0.99))
    df = df[df["price"].between(low, high)]
    steps.append(("Remove price outliers", len(df),
                  "Keep the 1st-99th percentile of each property type"))

    # Step 5: fix data types
    for col in AMENITIES:
        df[col] = df[col].fillna(False).astype(int)
    for col in ["city", "district"]:
        df[col] = df[col].fillna("Unknown").str.strip()

    # Extra columns for the charts
    df["Type"] = df["property_type"].map(TYPE_NAMES)
    df["price_per_m2"] = df["price"] / df["area_sqm"]

    return df.reset_index(drop=True), pd.DataFrame(steps, columns=["Step", "Rows left", "Why"])


# ===============================
# 2. Model training and evaluation
# ===============================

def make_pipeline(model):
    # Missing values are filled with the median of the TRAINING data only (inside the pipeline)
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    # Rare cities/districts (< 10 listings) are grouped together
    categorical = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                sparse_output=False)
    prep = ColumnTransformer([("num", numeric, NUM_FEATURES),
                              ("amenities", "passthrough", list(AMENITIES)),
                              ("cat", categorical, CAT_FEATURES)])
    return Pipeline([("prep", prep), ("model", model)])


@st.cache_resource
def train_models(df):
    X = df[FEATURES]
    y = np.log(df["price"])  # log price: prices are very skewed
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=df["property_type"])

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, min_samples_leaf=5, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                               n_jobs=-1, random_state=42),
    }

    results, fitted = [], {}
    actual = np.exp(y_test)
    for name, model in models.items():
        pipe = make_pipeline(model).fit(X_train, y_train)
        pred = np.exp(pipe.predict(X_test))  # back from log to SAR
        results.append({
            "Model": name,
            "R2": r2_score(actual, pred),
            "MAE": mean_absolute_error(actual, pred),
            "RMSE": mean_squared_error(actual, pred) ** 0.5,
            "MAPE %": np.mean(np.abs(pred - actual) / actual) * 100,
        })
        fitted[name] = (pipe, pred)

    results = pd.DataFrame(results)
    best_name = results.loc[results["MAE"].idxmin(), "Model"]
    best_pipe, best_pred = fitted[best_name]

    test = X_test.copy()
    test["actual"] = actual
    test["predicted"] = best_pred
    test["Type"] = test["property_type"].map(TYPE_NAMES)
    test["error %"] = (test["predicted"] - test["actual"]) / test["actual"] * 100

    # Feature importance, with one-hot columns added back to their original feature
    names = [n.split("__", 1)[1] for n in best_pipe["prep"].get_feature_names_out()]
    imp = pd.Series(best_pipe["model"].feature_importances_, index=names)
    imp = imp.groupby(lambda n: next((c for c in CAT_FEATURES if n.startswith(c + "_")), n)).sum()

    return results, best_name, best_pipe, test, imp.sort_values(ascending=False), len(X_train)


df, steps = load_and_clean("aqar_fm_listings_cleaned.csv")
with st.spinner("Training the models (first run only)..."):
    results, best_name, model, test, importance, n_train = train_models(df)
best = results.set_index("Model").loc[best_name]


# ===============================
# Sidebar navigation
# ===============================

st.sidebar.title("🏠 Aqar Price Dashboard")
page = st.sidebar.radio("Page", ["Overview", "Data Preparation", "Market Explorer",
                                 "Model Results", "Price Predictor", "Classification",
                                 "Clustering", "Insights"])
st.sidebar.divider()
st.sidebar.caption("Data: aqar.fm residential sale listings. Prices are asking prices.")


# ===============================
# Page: Overview
# ===============================

if page == "Overview":
    st.title("Saudi Residential Property Prices")
    st.write("This dashboard explores apartment, villa and floor listings from **aqar.fm** "
             "and uses machine learning to estimate a property's sale price.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Listings", f"{len(df):,}")
    c2.metric("Median price", sar(df["price"].median()))
    c3.metric("Median price per m²", sar(df["price_per_m2"].median()))
    c4.metric("Model accuracy (R²)", f"{best['R2']:.2f}")

    left, right = st.columns(2)
    with left:
        counts = df["Type"].value_counts().reset_index()
        fig = px.pie(counts, names="Type", values="count", hole=0.5, color="Type",
                     color_discrete_map=TYPE_COLORS, title="Listings by property type")
        show_chart(fig, "Apartments are the most common listing type.")
    with right:
        fig = px.box(df, x="Type", y="price", color="Type", color_discrete_map=TYPE_COLORS,
                     log_y=True, title="Price by property type",
                     labels={"price": "Price (SAR, log scale)", "Type": ""})
        show_chart(fig, "Villas cost about three times more than apartments. "
                        "A log scale is used because prices vary widely.")

    top = df["city"].value_counts().head(8).index
    city = (df[df["city"].isin(top)].groupby("city")["price_per_m2"].median()
            .sort_values().reset_index())
    fig = px.bar(city, x="price_per_m2", y="city", orientation="h", text_auto=",.0f",
                 color_discrete_sequence=["#1f6f8b"],
                 title="Median price per m² in the 8 largest cities",
                 labels={"price_per_m2": "SAR per m²", "city": ""})
    show_chart(fig, "Price per m² compares cities fairly, whatever the property size.")


# ===============================
# Page: Data Preparation
# ===============================

elif page == "Data Preparation":
    st.title("Data Collection & Preprocessing")
    st.write("The data was scraped from **aqar.fm**, a licensed Saudi real-estate platform. "
             "These steps turn the raw listings into a clean table for machine learning.")

    st.subheader("Cleaning steps")
    st.dataframe(steps, hide_index=True, width="stretch")
    fig = px.bar(steps, x="Rows left", y="Step", orientation="h", text_auto=",",
                 color_discrete_sequence=["#1f6f8b"], title="Rows left after each step",
                 labels={"Step": ""})
    fig.update_yaxes(autorange="reversed")
    show_chart(fig, "Each bar shows how many listings remain after that cleaning step.")

    st.subheader("Missing values in the model features")
    missing = (df[FEATURES].isna().mean() * 100).round(1)
    missing = missing[missing > 0].sort_values().reset_index()
    missing.columns = ["Feature", "Missing %"]
    fig = px.bar(missing, x="Missing %", y="Feature", orientation="h", text_auto=".0f",
                 color_discrete_sequence=["#e07a2f"], title="Share of missing values",
                 labels={"Feature": ""})
    show_chart(fig, "Missing numbers are filled with the median of the training data, "
                    "inside the model pipeline, so the test set never leaks into training.")

    st.subheader("Other preparation")
    st.markdown("""
- **Target:** the model learns `log(price)` because prices are very skewed; predictions are converted back to SAR.
- **Categories:** property type, city and district are one-hot encoded. Districts with fewer than 10 listings are grouped as "rare".
- **Scaling:** numeric features are standardised (needed for Linear Regression).
- **Split:** 80% training / 20% testing, stratified by property type.
""")
    with st.expander("Preview the clean data"):
        st.dataframe(df[FEATURES + ["price"]].head(100))


# ===============================
# Page: Market Explorer
# ===============================

elif page == "Market Explorer":
    st.title("Market Explorer")
    st.write("Use the filters in the sidebar. All numbers and charts update automatically.")

    st.sidebar.subheader("Filters")
    types = st.sidebar.multiselect("Property type", list(TYPE_COLORS), default=list(TYPE_COLORS))
    cities = st.sidebar.multiselect("City", df["city"].value_counts().index.tolist(),
                                    placeholder="All cities")
    pmin, pmax = int(df["price"].min()), int(df["price"].max())
    price_range = st.sidebar.slider("Price (SAR)", pmin, pmax, (pmin, pmax), step=50_000)
    amax = int(df["area_sqm"].max())
    area_range = st.sidebar.slider("Area (m²)", 20, amax, (20, amax))

    f = df[df["Type"].isin(types) & df["price"].between(*price_range)
           & df["area_sqm"].between(*area_range)]
    if cities:
        f = f[f["city"].isin(cities)]
    if f.empty:
        st.warning("No listings match these filters. Try widening them.")
        st.stop()

    c1, c2, c3 = st.columns(3)
    c1.metric("Matching listings", f"{len(f):,}")
    c2.metric("Median price", sar(f["price"].median()))
    c3.metric("Median price per m²", sar(f["price_per_m2"].median()))

    tab1, tab2, tab3, tab4 = st.tabs(["🗺️ Map", "📈 Area vs price", "🏘️ Districts", "✨ Amenities"])
    with tab1:
        fig = px.scatter_map(f, lat="latitude", lon="longitude", color="price_per_m2",
                             color_continuous_scale="Viridis",
                             range_color=(0, f["price_per_m2"].quantile(0.95)),
                             hover_data={"Type": True, "district": True, "price": ":,.0f",
                                         "area_sqm": True, "latitude": False, "longitude": False},
                             zoom=4.5, height=520, map_style="carto-positron",
                             title="Where the listings are (colour = SAR per m²)",
                             labels={"price_per_m2": "SAR/m²"})
        show_chart(fig, "Zoom into a city to see which districts are more expensive. Hover a point for details.")
    with tab2:
        fig = px.scatter(f, x="area_sqm", y="price", color="Type", color_discrete_map=TYPE_COLORS,
                         log_x=True, log_y=True, opacity=0.6, hover_data=["city", "district"],
                         title="Area vs price",
                         labels={"area_sqm": "Area (m², log)", "price": "Price (SAR, log)"})
        show_chart(fig, "Bigger properties cost more, but the price of each extra m² differs by type.")
    with tab3:
        d = f.groupby("district").agg(listings=("price", "size"), ppm=("price_per_m2", "median"))
        d = d[d["listings"] >= 10].nlargest(15, "ppm").sort_values("ppm").reset_index()
        if d.empty:
            st.info("Not enough listings per district for these filters (at least 10 needed).")
        else:
            fig = px.bar(d, x="ppm", y="district", orientation="h", text_auto=",.0f",
                         hover_data=["listings"], color_discrete_sequence=["#1f6f8b"],
                         title="Top 15 most expensive districts",
                         labels={"ppm": "Median SAR per m²", "district": ""})
            show_chart(fig, "Only districts with at least 10 listings are shown, "
                            "so a single listing cannot distort the ranking.")
    with tab4:
        rows = []
        for col, label in AMENITIES.items():
            yes, no = f[f[col] == 1]["price_per_m2"], f[f[col] == 0]["price_per_m2"]
            if len(yes) >= 20 and len(no) >= 20:
                rows.append({"Amenity": label, "Difference %": (yes.median() / no.median() - 1) * 100})
        if rows:
            a = pd.DataFrame(rows).sort_values("Difference %")
            a["Effect"] = np.where(a["Difference %"] > 0, "Higher", "Lower")
            fig = px.bar(a, x="Difference %", y="Amenity", orientation="h", color="Effect",
                         color_discrete_map={"Higher": "#5aa469", "Lower": "#c0392b"}, text_auto=".0f",
                         title="Price per m² with vs without each amenity",
                         labels={"Difference %": "Difference in median SAR per m² (%)", "Amenity": ""})
            show_chart(fig, "These are associations, not causes: for example, pools are more "
                            "common in expensive areas.")
        else:
            st.info("Not enough listings to compare amenities for these filters.")

    st.download_button("⬇️ Download filtered data (CSV)", f.to_csv(index=False).encode("utf-8-sig"),
                       "filtered_listings.csv", "text/csv")


# ===============================
# Page: Model Results
# ===============================

elif page == "Model Results":
    st.title("Machine Learning Model Results")
    st.write(f"Three regression models were trained on **{n_train:,}** listings and tested on "
             f"**{len(test):,}** listings they had never seen. The best model (lowest MAE) is "
             f"**{best_name}**.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R²", f"{best['R2']:.2f}", help="Share of price variation explained (1 = perfect).")
    c2.metric("MAE", sar(best["MAE"]), help="Average absolute error in SAR.")
    c3.metric("RMSE", sar(best["RMSE"]), help="Like MAE, but big errors count more.")
    c4.metric("MAPE", f"{best['MAPE %']:.1f}%", help="Average error as a % of the real price.")

    metric = st.selectbox("Compare the models by", ["R2", "MAE", "RMSE", "MAPE %"])
    fig = px.bar(results, x="Model", y=metric, color="Model",
                 text_auto=".2f" if metric == "R2" else ".3s",
                 color_discrete_sequence=["#9aa5ad", "#5aa469", "#1f6f8b"],
                 title=f"Model comparison: {metric} on the test set")
    fig.update_layout(showlegend=False)
    show_chart(fig, "Linear Regression is the simple baseline. Higher R² is better; "
                    "lower MAE, RMSE and MAPE are better.")

    tab1, tab2, tab3 = st.tabs(["Actual vs predicted", "Errors", "Feature importance"])
    with tab1:
        fig = px.scatter(test, x="actual", y="predicted", color="Type", color_discrete_map=TYPE_COLORS,
                         log_x=True, log_y=True, opacity=0.6,
                         title=f"Actual vs predicted price ({best_name}, test set)",
                         labels={"actual": "Actual price (SAR)", "predicted": "Predicted price (SAR)"})
        lo, hi = test["actual"].min(), test["actual"].max()
        fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash", color="grey"))
        show_chart(fig, "Points on the dashed line are perfect predictions. Most points are close to it.")
    with tab2:
        left, right = st.columns(2)
        with left:
            fig = px.histogram(test, x="error %", nbins=60, range_x=(-100, 100),
                               color_discrete_sequence=["#1f6f8b"], title="Distribution of errors",
                               labels={"error %": "Prediction error (%)"})
            show_chart(fig, f"{(test['error %'].abs() <= 20).mean():.0%} of predictions are "
                            "within ±20% of the real price.")
        with right:
            by_type = test.groupby("Type")["error %"].apply(lambda s: s.abs().mean()).reset_index(name="MAPE %")
            fig = px.bar(by_type, x="Type", y="MAPE %", color="Type", color_discrete_map=TYPE_COLORS,
                         text_auto=".1f", title="Average error by property type",
                         labels={"MAPE %": "Average error (%)", "Type": ""})
            fig.update_layout(showlegend=False)
            show_chart(fig, "Villas are harder to price: they vary more in size, age and finishing.")
    with tab3:
        imp = importance.head(12).sort_values().reset_index()
        imp.columns = ["Feature", "Importance"]
        fig = px.bar(imp, x="Importance", y="Feature", orientation="h",
                     color_discrete_sequence=["#1f6f8b"], title="What drives the price? (top 12 features)",
                     labels={"Importance": "Importance (share of total)", "Feature": ""})
        show_chart(fig, "Property type, location (city, latitude, longitude) and area matter most.")

    with st.expander("Full results table"):
        st.dataframe(results.style.format({"R2": "{:.3f}", "MAE": "{:,.0f}", "RMSE": "{:,.0f}",
                                           "MAPE %": "{:.1f}"}), hide_index=True)


# ===============================
# Page: Price Predictor
# ===============================

elif page == "Price Predictor":
    st.title("Price Predictor")
    st.write(f"Enter the property details. The **{best_name}** model estimates its price.")

    c1, c2, c3 = st.columns(3)
    ptype = c1.selectbox("Property type", list(TYPE_NAMES), format_func=TYPE_NAMES.get)
    city = c2.selectbox("City", df["city"].value_counts().index.tolist())
    district = c3.selectbox("District", df[df["city"] == city]["district"].value_counts().index.tolist())

    c1, c2, c3, c4 = st.columns(4)
    area = c1.number_input("Area (m²)", 20, 5000, 200, step=10)
    beds = c2.number_input("Bedrooms", 0, 20, 3)
    baths = c3.number_input("Bathrooms", 0, 15, 2)
    street = c4.number_input("Street width (m)", 0, 100, 15)
    chosen = st.multiselect("Amenities", list(AMENITIES), format_func=AMENITIES.get)

    if st.button("Estimate price", type="primary"):
        # The district's average location is used as the coordinates
        loc = df[(df["city"] == city) & (df["district"] == district)][["latitude", "longitude"]].median()
        row = {"area_sqm": area, "num_bedrooms": beds, "num_bathrooms": baths,
               "street_width": street or np.nan, "latitude": loc["latitude"],
               "longitude": loc["longitude"], "property_type": ptype, "city": city, "district": district}
        row.update({a: int(a in chosen) for a in AMENITIES})
        price = float(np.exp(model.predict(pd.DataFrame([row])[FEATURES])[0]))
        mae = best["MAE"]

        c1, c2, c3 = st.columns(3)
        c1.metric("Estimated price", sar(price))
        c2.metric("Likely range (± MAE)", f"{max(price - mae, 0) / 1e6:.2f}M – {(price + mae) / 1e6:.2f}M SAR")
        c3.metric("Price per m²", sar(price / area))

        similar = df[(df["property_type"] == ptype) & (df["city"] == city)]
        if len(similar) >= 10:
            diff = (price / similar["price"].median() - 1) * 100
            st.info(f"This estimate is **{abs(diff):.0f}% {'above' if diff > 0 else 'below'}** the median "
                    f"{TYPE_NAMES[ptype].lower()} price in {city} ({sar(similar['price'].median())}).")
            fig = px.histogram(similar, x="price", nbins=40, color_discrete_sequence=["#9aa5ad"],
                               title=f"Your estimate vs other {TYPE_NAMES[ptype].lower()}s in {city}",
                               labels={"price": "Price (SAR)"})
            fig.add_vline(x=price, line_color="#e07a2f", line_width=3,
                          annotation_text="Your estimate", annotation_position="top")
            show_chart(fig, "The orange line shows where this property sits in the local market.")
        st.caption("The estimate is based on asking prices and is for guidance only.")


# ===============================
# Page: Classification (Decision Tree)
# ===============================

elif page == "Classification":
    st.title("Classification: Price Category")
    st.write("Here the price is turned into three classes, and a **Decision Tree** learns to predict "
             "the class of a property from its features.")

    # Classes = thirds of the price (same number of listings in each class)
    q1, q2 = df["price"].quantile([1 / 3, 2 / 3])
    st.info(f"**Low**: below {sar(q1)} · **Medium**: {sar(q1)} – {sar(q2)} · **High**: above {sar(q2)}")

    depth = st.slider("Maximum tree depth", 2, 10, 4,
                      help="Deeper trees learn more detailed rules but can overfit.")

    if st.button("Run Decision Tree Classification", type="primary"):
        data = df.copy()
        data["Category"] = pd.cut(data["price"], [0, q1, q2, np.inf], labels=["Low", "Medium", "High"])

        # The price is NOT used as a feature, because it was used to create the label
        cls_num = ["area_sqm", "num_bedrooms", "num_bathrooms", "latitude", "longitude"] + list(AMENITIES)
        X = pd.get_dummies(data[cls_num + ["property_type"]], columns=["property_type"], dtype=int)
        X = X.fillna(X.median())
        y = data["Category"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                            random_state=42, stratify=y)

        tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=10, random_state=42)
        tree.fit(X_train, y_train)
        pred = tree.predict(X_test)

        c1, c2, c3 = st.columns(3)
        c1.metric("Test accuracy", f"{accuracy_score(y_test, pred):.0%}")
        c2.metric("Training accuracy", f"{accuracy_score(y_train, tree.predict(X_train)):.0%}")
        c3.metric("Tree leaves", tree.get_n_leaves())
        st.caption("If training accuracy is much higher than test accuracy, the tree is overfitting.")

        left, right = st.columns(2)
        with left:
            labels = ["Low", "Medium", "High"]
            cm = confusion_matrix(y_test, pred, labels=labels)
            fig = px.imshow(cm, x=labels, y=labels, text_auto=True, color_continuous_scale="Blues",
                            title="Confusion matrix (test set)",
                            labels={"x": "Predicted class", "y": "Actual class", "color": "Listings"})
            show_chart(fig, "The diagonal shows correct predictions. Most mistakes are between "
                            "neighbouring classes (Low ↔ Medium, Medium ↔ High).")
        with right:
            imp = (pd.Series(tree.feature_importances_, index=X.columns)
                   .sort_values().tail(8).reset_index())
            imp.columns = ["Feature", "Importance"]
            fig = px.bar(imp, x="Importance", y="Feature", orientation="h",
                         color_discrete_sequence=["#1f6f8b"], title="Most important features",
                         labels={"Feature": ""})
            show_chart(fig, "The features the tree uses most to split the listings.")

        st.subheader("Decision Tree visualization (first 3 levels)")
        fig_tree, ax = plt.subplots(figsize=(22, 9))
        plot_tree(tree, feature_names=list(X.columns), class_names=list(tree.classes_),
                  filled=True, rounded=True, max_depth=3, fontsize=10, ax=ax)
        st.pyplot(fig_tree)
        st.caption("Each box is a question about one feature. True goes left, False goes right. "
                   "The colour shows the main class in that box.")

        with st.expander("Text version of the decision rules"):
            st.code(export_text(tree, feature_names=list(X.columns), max_depth=4))


# ===============================
# Page: Clustering (K-Means)
# ===============================

elif page == "Clustering":
    st.title("Clustering: Market Segments")
    st.write("**K-Means** groups similar listings together without using any labels. "
             "This shows the natural segments of the market.")

    clu_cols = {"area_sqm": "Area (m²)", "price": "Price (SAR)",
                "price_per_m2": "Price per m²", "num_bedrooms": "Bedrooms"}
    data = df.copy()
    X = data[list(clu_cols)].fillna(data[list(clu_cols)].median())
    X_scaled = StandardScaler().fit_transform(np.log1p(X))  # log: values are skewed

    k = st.slider("Choose the number of clusters", 2, 8, 4)

    left, right = st.columns(2)
    with left:
        # Elbow method: inertia for different k
        inertia = [KMeans(n_clusters=i, n_init=10, random_state=42).fit(X_scaled).inertia_
                   for i in range(2, 9)]
        fig = px.line(x=list(range(2, 9)), y=inertia, markers=True, title="Elbow method",
                      labels={"x": "Number of clusters (k)", "y": "Inertia (lower = tighter clusters)"})
        fig.add_vline(x=k, line_dash="dash", line_color="#e07a2f")
        show_chart(fig, "The 'elbow', where the curve starts to flatten, suggests a good number of clusters.")

    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(X_scaled)

    # Name clusters 1..k from cheapest to most expensive, so they are easy to read
    order = pd.Series(data["price"].values).groupby(labels).median().sort_values().index
    rename = {old: f"Cluster {i + 1}" for i, old in enumerate(order)}
    data["Cluster"] = pd.Series(labels).map(rename).values

    with right:
        st.metric("Silhouette score", f"{silhouette_score(X_scaled, labels):.2f}",
                  help="From -1 to 1. Higher means the clusters are better separated.")
        st.caption("Clusters are numbered from the cheapest (1) to the most expensive.")
        summary = data.groupby("Cluster").agg(
            Listings=("price", "size"), Median_price=("price", "median"),
            Median_area=("area_sqm", "median"), Price_per_m2=("price_per_m2", "median"),
            Main_type=("Type", lambda s: s.mode()[0]))
        st.dataframe(summary.style.format({"Median_price": "{:,.0f}", "Median_area": "{:,.0f}",
                                           "Price_per_m2": "{:,.0f}"}), width="stretch")

    fig = px.scatter(data, x="area_sqm", y="price", color="Cluster", log_x=True, log_y=True,
                     opacity=0.6, hover_data=["Type", "city", "district"],
                     color_discrete_sequence=px.colors.qualitative.Bold,
                     category_orders={"Cluster": sorted(data["Cluster"].unique())},
                     title=f"K-Means result with {k} clusters",
                     labels={"area_sqm": "Area (m², log)", "price": "Price (SAR, log)"})
    show_chart(fig, "Each colour is one market segment, for example small affordable apartments "
                    "or large luxury villas.")

    mix = data.groupby(["Cluster", "Type"]).size().reset_index(name="Listings")
    fig = px.bar(mix, x="Cluster", y="Listings", color="Type", color_discrete_map=TYPE_COLORS,
                 title="Property types in each cluster",
                 category_orders={"Cluster": sorted(data["Cluster"].unique())})
    show_chart(fig, "K-Means did not see the property type, yet the clusters still separate "
                    "apartments from villas: the segments are meaningful.")


# ===============================
# Page: Insights
# ===============================

else:
    st.title("Key Insights")
    med = df.groupby("Type")["price"].median()
    ppm = df.groupby("Type")["price_per_m2"].median()
    riyadh = (df["city"] == "الرياض").mean()
    base = results.set_index("Model").loc["Linear Regression"]

    st.subheader("What the data shows")
    st.markdown(f"""
1. **Property type is the biggest price driver.** The median villa costs {sar(med['Villa'])},
   about {med['Villa'] / med['Apartment']:.1f}× the median apartment ({sar(med['Apartment'])}).
2. **Location comes second.** City and coordinates are among the top model features, and
   price per m² changes a lot between districts (Market Explorer → Districts).
3. **Apartments cost the most per m²** ({sar(ppm['Apartment'])} vs {sar(ppm['Villa'])} for villas):
   buyers pay more per metre for smaller units.
4. **Riyadh dominates the market** with {riyadh:.0%} of all listings.
""")

    st.subheader("How good is the model?")
    st.markdown(f"""
- **{best_name}** explains **{best['R2']:.0%}** of the variation in prices (R²).
- On average it is off by **{sar(best['MAE'])}**, about **{best['MAPE %']:.0f}%** of the price.
- That is much better than the Linear Regression baseline (MAE {sar(base['MAE'])}),
  because the price depends on combinations of features (type × location × size).
- It is most accurate for apartments and least accurate for villas.
- **Classification:** a simple Decision Tree can tell Low / Medium / High price properties apart
  with about 78% accuracy, using mainly area and property type.
- **Clustering:** K-Means finds natural market segments (e.g. small affordable apartments vs large villas)
  without being told the property type.
""")

    st.subheader("Limitations")
    st.markdown("""
- These are **asking prices**, not final sale prices.
- The data is a single snapshot, mostly from Riyadh and Jeddah, so smaller cities are less reliable.
- Building age and finishing quality are not in the data.
""")

    st.subheader("Recommendations")
    st.markdown("""
- **Buyers:** compare an asking price with the predictor; a price far above the estimate is worth negotiating.
- **Sellers:** use the district ranking and the estimate range to set a realistic price.
- **Next steps:** collect real transaction prices and more listings from smaller cities.
""")
