
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="AutoValue | Car Price Predictor",
    page_icon="🚗",
    layout="wide"
)

# ----------------------------------
# CUSTOM CSS
# ----------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #101114;
    color: #FFFFFF;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

h1, h2, h3 {
    color: #FFFFFF;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #F5A623;
    margin-bottom: 0px;
}

.subtitle {
    color: #A7A7A7;
    font-size: 16px;
    margin-bottom: 30px;
}

.section-title {
    color: #F5A623;
    font-size: 21px;
    font-weight: 700;
    margin-bottom: 15px;
}

div[data-testid="stForm"] {
    background-color: #191A1F;
    border: 1px solid #303139;
    border-radius: 14px;
    padding: 22px;
}

div[data-testid="stButton"] button {
    background-color: #F5A623;
    color: #111111;
    font-weight: bold;
    border: none;
    border-radius: 8px;
    height: 48px;
    width: 100%;
}

div[data-testid="stButton"] button:hover {
    background-color: #FFBD4A;
    color: #111111;
}

div[data-testid="stMetric"] {
    background-color: #191A1F;
    border: 1px solid #303139;
    padding: 20px;
    border-radius: 12px;
}

div[data-testid="stMetricValue"] {
    color: #F5A623;
}

label {
    color: #DDDDDD !important;
}

</style>
""", unsafe_allow_html=True)


# ----------------------------------
# INDIAN NUMBER FORMAT FUNCTION
# ----------------------------------

def indian_format(number):

    s = str(int(round(number)))

    if len(s) <= 3:
        return s

    last_three = s[-3:]
    remaining = s[:-3]

    parts = []

    while len(remaining) > 2:
        parts.insert(0, remaining[-2:])
        remaining = remaining[:-2]

    if remaining:
        parts.insert(0, remaining)

    return ",".join(parts + [last_three])


# ----------------------------------
# HEADER
# ----------------------------------

st.markdown(
    '<div class="main-title">AutoValue 🚗</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart Used Car Price Prediction | Know Your Car\'s Worth</div>',
    unsafe_allow_html=True
)

st.divider()


# ----------------------------------
# LOAD SAVED MODEL
# ----------------------------------

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "car_price_model.pkl"
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

try:
    model_data = load_model()

    model = model_data["model"]
    imputer = model_data["imputer"]
    encoder = model_data["encoder"]
    feature_columns = model_data["feature_columns"]

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# ----------------------------------
# PREPROCESSING CONFIGURATION
# ----------------------------------

cat_cols = [
    "brand",
    "fuel",
    "seller_type",
    "transmission",
    "owner"
]

imputer_cols = [
    "engine",
    "mileage",
    "max_power",
    "seats"
]

REFERENCE_YEAR = 2026


# Get available categories from fitted encoder

categories = encoder.categories_

brand_options = categories[0].tolist()
fuel_options = categories[1].tolist()
seller_options = categories[2].tolist()
transmission_options = categories[3].tolist()
owner_options = categories[4].tolist()


# ----------------------------------
# INPUT FORM
# ----------------------------------

st.markdown(
    '<div class="section-title">Enter Your Car Details</div>',
    unsafe_allow_html=True
)

with st.form("car_prediction_form"):

    st.subheader("🚘 Basic Information")

    col1, col2 = st.columns(2)

    with col1:

        brand = st.selectbox(
            "Car Brand",
            options=brand_options
        )

        year = st.number_input(
            "Manufacturing Year",
            min_value=1990,
            max_value=REFERENCE_YEAR,
            value=2020,
            step=1
        )

        km_driven = st.number_input(
            "Kilometres Driven",
            min_value=0,
            max_value=1000000,
            value=50000,
            step=1000
        )

        fuel = st.selectbox(
            "Fuel Type",
            options=fuel_options
        )

        seller_type = st.selectbox(
            "Seller Type",
            options=seller_options
        )

    with col2:

        transmission = st.selectbox(
            "Transmission",
            options=transmission_options
        )

        owner = st.selectbox(
            "Previous Owner",
            options=owner_options
        )

        mileage = st.number_input(
            "Mileage (kmpl)",
            min_value=0.0,
            max_value=100.0,
            value=20.0,
            step=0.1
        )

        engine = st.number_input(
            "Engine (CC)",
            min_value=0.0,
            max_value=10000.0,
            value=1200.0,
            step=50.0
        )

    st.divider()

    st.subheader("⚙️ Engine & Performance")

    col3, col4 = st.columns(2)

    with col3:

        max_power = st.number_input(
            "Maximum Power (bhp)",
            min_value=0.0,
            max_value=2000.0,
            value=80.0,
            step=1.0
        )

    with col4:

        seats = st.number_input(
            "Number of Seats",
            min_value=1.0,
            max_value=20.0,
            value=5.0,
            step=1.0
        )

    st.write("")

    predict_button = st.form_submit_button(
        "Predict Car Price"
    )


# ----------------------------------
# PREDICTION
# ----------------------------------

if predict_button:

    try:

        # Calculate vehicle age
        age_vehicle = REFERENCE_YEAR - year

        # Create input dataframe
        input_data = pd.DataFrame([{
            "brand": brand,
            "age_vehicle": age_vehicle,
            "km_driven": km_driven,
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
            "owner": owner,
            "mileage": mileage,
            "engine": engine,
            "max_power": max_power,
            "seats": seats
        }])

        # 1. Impute missing numerical features
        imputed_values = imputer.transform(
            input_data[imputer_cols]
        )

        imputed_df = pd.DataFrame(
            imputed_values,
            columns=imputer_cols
        )

        # 2. One-hot encode categorical features
        encoded_values = encoder.transform(
            input_data[cat_cols]
        )

        encoded_columns = encoder.get_feature_names_out(
            cat_cols
        )

        encoded_df = pd.DataFrame(
            encoded_values,
            columns=encoded_columns
        )

        # 3. Combine processed features
        other_numeric_cols = [
            "age_vehicle",
            "km_driven"
        ]

        processed_data = pd.concat(
            [
                input_data[other_numeric_cols].reset_index(drop=True),
                imputed_df.reset_index(drop=True),
                encoded_df.reset_index(drop=True)
            ],
            axis=1
        )

        # 4. Check feature compatibility
        missing_features = [
            col for col in feature_columns
            if col not in processed_data.columns
        ]

        if missing_features:
            st.error(
                "Feature mismatch. Missing columns: "
                + ", ".join(missing_features)
            )
            st.stop()

        # 5. Match exact training feature order
        processed_data = processed_data.reindex(
            columns=feature_columns
        )

        # 6. Predict car price
        prediction = model.predict(processed_data)

        predicted_price = float(prediction[0])

        # ----------------------------------
        # DISPLAY RESULT
        # ----------------------------------

        st.divider()

        st.markdown("### 💰 Estimated Selling Price")

        st.markdown(f"""
        <div style="
            text-align:center;
            padding:30px;
            background-color:#191A1F;
            border:1px solid #303139;
            border-radius:14px;
            margin-top:15px;
        ">
            <h1 style="
                color:#F5A623;
                font-size:42px;
                margin:0;
            ">
                ₹ {indian_format(predicted_price)}
            </h1>

        </div>
        """, unsafe_allow_html=True)

        st.caption(
            "Note: This is a machine-learning estimate, "
            "not a guaranteed market price."
        )

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# ----------------------------------
# FOOTER
# ----------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#777777;">
        AutoValue | Used Car Price Prediction
        <br>
        Built with Python, Scikit-learn and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)

