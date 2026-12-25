import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# PAGE CONFIG 
st.set_page_config(page_title="Tourism Experience Analytics", layout="wide")

# PATH SETUP 
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "merged_cleaned_dataset.csv"
REG_MODEL_PATH = PROJECT_ROOT / "models" / "regression_model.pkl"
CLF_MODEL_PATH = PROJECT_ROOT / "models" / "classification_model.pkl"

# CACHED LOAD FUNCTIONS 
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_models():
    reg = joblib.load(REG_MODEL_PATH)
    clf = joblib.load(CLF_MODEL_PATH)
    return reg, clf

# LOAD DATA & MODELS 
with st.spinner("Loading data and models..."):
    df = load_data()
    reg_model, clf_model = load_models()

# Compute sensible defaults for features expected by the models but not
# collected via the UI (these were causing missing-column errors at predict)
try:
    GLOBAL_USER_AVG = df["Rating"].mean()
except Exception:
    GLOBAL_USER_AVG = 0.0

try:
    GLOBAL_ATTR_AVG = df["Rating"].mean()
except Exception:
    GLOBAL_ATTR_AVG = 0.0

try:
    GLOBAL_ATTR_VISIT_COUNT = int(df.groupby("Attraction").size().mean())
except Exception:
    GLOBAL_ATTR_VISIT_COUNT = 0

# APP TITLE 
st.title("🌍 Tourism Experience Analytics System")

menu = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Predict Rating", "Predict Visit Mode", "Recommend Attractions"]
)


#DASHBOARD 
if menu == "Dashboard":

    st.subheader("📊 Tourism Analytics Dashboard")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Users", df["UserId"].nunique())
    col2.metric("Total Attractions", df["AttractionId"].nunique())
    col3.metric("Total Transactions", len(df))

    st.divider()

    st.write("### ⭐ Top 10 Attractions (by Avg Rating)")
    top_attr = (
        df.groupby("Attraction")["Rating"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )
    st.dataframe(top_attr)

    st.divider()

    st.write("### 🧳 Visit Mode Distribution")
    st.bar_chart(df["VisitMode"].value_counts())


# PREDICT RATING 
elif menu == "Predict Rating":

    st.subheader("⭐ Predict Attraction Rating (Regression)")

    visit_year = st.number_input("Visit Year", 2000, 2035, 2024)
    visit_month = st.slider("Visit Month", 1, 12, 6)

    visit_mode = st.selectbox("Visit Mode", sorted(df["VisitMode"].unique()))
    attraction_type = st.selectbox("Attraction Type", sorted(df["AttractionType"].unique()))

    country = st.selectbox("Country", sorted(df["Country"].unique()))
    region = st.selectbox("Region", sorted(df["Region"].unique()))
    continent = st.selectbox("Continent", sorted(df["Continent"].unique()))

    if st.button("Predict Rating"):

        input_data = pd.DataFrame([{
            "VisitYear": visit_year,
            "VisitMonth": visit_month,
            "VisitMode": visit_mode,
            "AttractionType": attraction_type,
            "Country": country,
            "Region": region,
            "Continent": continent,
            # model expects these features; supply sensible defaults
            "User_Avg_Rating": GLOBAL_USER_AVG,
            "Attraction_Avg_Rating": GLOBAL_ATTR_AVG,
            "Attraction_Visit_Count": GLOBAL_ATTR_VISIT_COUNT
        }])

        with st.spinner("Predicting rating..."):
            pred = reg_model.predict(input_data)[0]

        st.success(f"Predicted Rating: {pred:.2f} / 5")


# PREDICT VISIT MODE 
elif menu == "Predict Visit Mode":

    st.subheader("🧳 Predict Visit Mode (Classification)")

    visit_year = st.number_input("Visit Year", 2000, 2035, 2024)
    visit_month = st.slider("Visit Month", 1, 12, 6)

    attraction_type = st.selectbox("Attraction Type", sorted(df["AttractionType"].unique()))
    country = st.selectbox("Country", sorted(df["Country"].unique()))
    region = st.selectbox("Region", sorted(df["Region"].unique()))
    continent = st.selectbox("Continent", sorted(df["Continent"].unique()))

    if st.button("Predict Visit Mode"):

        input_data = pd.DataFrame([{
            "VisitYear": visit_year,
            "VisitMonth": visit_month,
            "AttractionType": attraction_type,
            "Country": country,
            "Region": region,
            "Continent": continent,
            # include model-required defaults
            "User_Avg_Rating": GLOBAL_USER_AVG,
            "Attraction_Avg_Rating": GLOBAL_ATTR_AVG,
            "Attraction_Visit_Count": GLOBAL_ATTR_VISIT_COUNT
        }])

        with st.spinner("Predicting visit mode..."):
            pred = clf_model.predict(input_data)[0]

        st.success(f"Predicted Visit Mode: {pred}")



# RECOMMEND ATTRACTIONS 
elif menu == "Recommend Attractions":

    st.subheader("🎯 Attraction Recommendation")

    attraction_type = st.selectbox(
        "Select Attraction Type",
        sorted(df["AttractionType"].unique())
    )

    top_n = st.slider("How many recommendations?", 1, 10, 5)

    if st.button("Recommend"):

        with st.spinner("Generating recommendations..."):
            subset = df[df["AttractionType"] == attraction_type]

            recs = (
                subset.groupby("Attraction")["Rating"]
                .mean()
                .sort_values(ascending=False)
                .head(top_n)
            )

        st.write(f"Top {top_n} Recommendations for **{attraction_type}**")
        st.dataframe(recs)
