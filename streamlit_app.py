import joblib
import pandas as pd
import streamlit as st

## Page config (must be the first Streamlit command)
st.set_page_config(page_title="Housing Price Predictor", layout="centered")

## Load trained model
model = joblib.load('best_model_linear_regression.pkl')

## Page design - simple, warm, house-themed background
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(to bottom right, #fdf6ec, #e8dcc8);
    }
    .stApp, .stApp p, .stApp label, .stApp span, .stApp div {
        color: #2b2118;
    }
    .stApp h1, .stApp h2, .stApp h3 {
        color: #4a3628;
    }
    [data-testid="stMetricValue"] {
        color: #4a3628;
    }
    [data-testid="stMetricLabel"] {
        color: #2b2118;
    }
    </style>
    """,
    unsafe_allow_html=True
)

## Header
st.title("Housing Price Predictor")
st.write("Fill in the property details below to get an estimated price.")
st.divider()

## Input options (based on the actual dataset categories)
locations = ['Delhi', 'Gurugram', 'Indore', 'Jaipur', 'Kanpur', 'Lucknow', 'Noida', 'Prayagraj']
street_types = ['Corner Plot', 'Gated Society', 'Highway Facing', 'Main Road', 'Residential Lane']
furnishing_types = ['Furnished', 'Semi-Furnished', 'Unfurnished']
property_types = ['Apartment', 'Duplex', 'Independent House', 'Villa']
pool_options = ['No', 'Yes']

## --- Basic details ---
st.subheader("Basic Details")
col1, col2 = st.columns(2)
with col1:
    location_selected = st.selectbox("Location", locations)
    property_type_selected = st.selectbox("Property Type", property_types)
with col2:
    street_type_selected = st.selectbox("Street Type", street_types)
    furnishing_selected = st.selectbox("Furnishing", furnishing_types)

has_pool_selected = st.radio("Has Pool?", pool_options, horizontal=True)

## --- Size & specs ---
st.subheader("Size & Specifications")
area_sqft_selected = st.slider("Area (sqft)", min_value=700, max_value=10000, value=2000, step=50)
rooms_selected = st.slider("Number of Rooms", min_value=2, max_value=7, value=3)
build_year_selected = st.slider("Build Year", min_value=1985, max_value=2024, value=2010)

st.divider()

## Predict button
if st.button("Predict House Price", use_container_width=True):
    with st.spinner("Calculating..."):
        ## Convert input into a DataFrame matching the raw feature columns
        df_input = pd.DataFrame({
            'Area_SqFt': [area_sqft_selected],
            'Rooms': [rooms_selected],
            'Build_Year': [build_year_selected],
            'Location': [location_selected],
            'Street_Type': [street_type_selected],
            'Furnishing': [furnishing_selected],
            'Property_Type': [property_type_selected],
            'Has_Pool': [has_pool_selected]
        })

        ## One-hot encode the same way as training (drop_first=True)
        df_input = pd.get_dummies(df_input, drop_first=True)

        ## Align to the exact columns the model was trained on
        df_input = df_input.reindex(columns=model.feature_names_in_, fill_value=0)

        ## Predict
        predicted_price = model.predict(df_input)[0]

    st.success("Prediction complete!")
    st.metric(label="Estimated House Price", value=f"₹{predicted_price:,.2f}")