import joblib
import numpy as np
import pandas as pd
import streamlit as st

## Load trained model
model = joblib.load("housing_price_ft_c2_model.pkl")

## Streamlit app
st.title("Housing Price Prediction")

## Define the input options (from actual dataset categories)
locations = ['Delhi', 'Gurugram', 'Indore', 'Jaipur', 'Kanpur', 'Lucknow', 'Noida', 'Prayagraj']
street_types = ['Corner Plot', 'Gated Society', 'Highway Facing', 'Main Road', 'Residential Lane']
furnishing_types = ['Furnished', 'Semi-Furnished', 'Unfurnished']
property_types = ['Apartment', 'Duplex', 'Independent House', 'Villa']
pool_options = ['No', 'Yes']

## User inputs
location_selected = st.selectbox("Select Location", locations)
street_type_selected = st.selectbox("Select Street Type", street_types)
furnishing_selected = st.selectbox("Select Furnishing", furnishing_types)
property_type_selected = st.selectbox("Select Property Type", property_types)
has_pool_selected = st.selectbox("Has Pool?", pool_options)

area_sqft_selected = st.slider("Select Area (sqft)",
                                min_value=700,
                                max_value=10000,
                                value=2000)
rooms_selected = st.slider("Select Number of Rooms",
                            min_value=2,
                            max_value=7,
                            value=3)
build_year_selected = st.slider("Select Build Year",
                                 min_value=1985,
                                 max_value=2024,
                                 value=2010)

## Predict button
if st.button("Predict House Price"):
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

    ## One-hot encoding
    df_input = pd.get_dummies(df_input,
                               columns=['Location', 'Street_Type', 'Furnishing', 'Property_Type'])

    ## Align to the exact columns the model was trained on
    df_input = df_input.reindex(columns=model.feature_names_in_, fill_value=0)

    ## Predict
    y_unseen_pred = model.predict(df_input)[0]
    st.success(f"Predicted House Price: ${y_unseen_pred:,.2f}")

## Page design
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(to bottom right, #f5f7fa, #c3cfe2);
    }
    </style>
    """,
    unsafe_allow_html=True
)