import joblib
import numpy as np
import pandas as pd
import streamlit as st

## Page config (must be the first Streamlit command)
st.set_page_config(page_title="Housing Price Predictor", page_icon="🏠", layout="centered")

## Load trained model
model = joblib.load('price_best_lr_model.pkl')

## Page design
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(to bottom right, #f5f7fa, #c3cfe2);
    }
    /* Make all text a dark slate so it reads clearly on the light gradient */
    .stApp, .stApp p, .stApp label, .stApp span, .stApp div {
        color: #1f2d3d;
    }
    .stApp h1, .stApp h2, .stApp h3 {
        color: #14213d;
    }
    /* Metric value/label */
    [data-testid="stMetricValue"] {
        color: #14213d;
    }
    [data-testid="stMetricLabel"] {
        color: #1f2d3d;
    }
    </style>
    """,
    unsafe_allow_html=True
)

## Header
st.title("🏠 Housing Price Predictor")
st.write("Fill in the property details below to estimate its price.")
st.divider()

## Define the input options (from actual dataset categories)
locations = ['Delhi', 'Gurugram', 'Indore', 'Jaipur', 'Kanpur', 'Lucknow', 'Noida', 'Prayagraj']
street_types = ['Corner Plot', 'Gated Society', 'Highway Facing', 'Main Road', 'Residential Lane']
furnishing_types = ['Furnished', 'Semi-Furnished', 'Unfurnished']
property_types = ['Apartment', 'Duplex', 'Independent House', 'Villa']
pool_options = ['No', 'Yes']

## --- Basic details ---
st.subheader("📍 Basic Details")
col1, col2 = st.columns(2)
with col1:
    location_selected = st.selectbox("Location", locations)
    property_type_selected = st.selectbox("Property Type", property_types)
with col2:
    street_type_selected = st.selectbox("Street Type", street_types)
    furnishing_selected = st.selectbox("Furnishing", furnishing_types)

has_pool_selected = st.radio("Has Pool?", pool_options, horizontal=True)

## --- Size & specs ---
st.subheader("📐 Size & Specifications")
area_sqft_selected = st.slider("Area (sqft)", min_value=700, max_value=10000, value=2000, step=50)
rooms_selected = st.slider("Number of Rooms", min_value=2, max_value=7, value=3)
build_year_selected = st.slider("Build Year", min_value=1985, max_value=2024, value=2010)

st.divider()

## Predict button
if st.button("💰 Predict House Price", use_container_width=True):
    with st.spinner("Calculating..."):
        ## Convert input data to a DataFrame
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

        ## Apply the SAME feature engineering as Cycle 2 (ft_c2)
        df_input['Area_SqFt_sq'] = df_input['Area_SqFt'] ** 2

        pt_dummies = pd.get_dummies(df_input['Property_Type'], prefix='PT')
        for c in pt_dummies.columns:
            df_input[f'Area_x_{c}'] = df_input['Area_SqFt'] * pt_dummies[c]

        df_input['Area_x_Pool'] = df_input['Area_SqFt'] * (df_input['Has_Pool'] == 'Yes').astype(int)

        ## One-hot encoding (Has_Pool included so Has_Pool_Yes reaches the model)
        df_input = pd.get_dummies(df_input,
                                   columns=['Location', 'Street_Type', 'Furnishing', 'Property_Type', 'Has_Pool'])

        ## Align to the exact columns the model was trained on
        df_input = df_input.reindex(columns=model.feature_names_in_, fill_value=0)

        ## Predict
        y_unseen_pred = model.predict(df_input)[0]

    st.success("Prediction complete!")
    st.metric(label="Estimated House Price", value=f"${y_unseen_pred:,.2f}")