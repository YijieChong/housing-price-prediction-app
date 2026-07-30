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
    /* Predict button styling */
    .stButton > button {
        background-color: #a1682c;
        color: #ffffff;
        border: none;
        font-weight: 600;
        padding: 0.6rem 1rem;
    }
    .stButton > button:hover {
        background-color: #8a5623;
        color: #ffffff;
    }
    .stButton > button:active {
        background-color: #73461c;
        color: #ffffff;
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
        ## Start with numeric features
        df_input = pd.DataFrame({
            'Area_SqFt': [area_sqft_selected],
            'Rooms': [rooms_selected],
            'Build_Year': [build_year_selected],
        })

        ## Create all model columns, default to 0 (this includes every dummy column)
        df_input = df_input.reindex(columns=model.feature_names_in_, fill_value=0)

        ## Manually set the correct dummy column to 1 based on user selection
        ## (drop_first=True was used during training, so the baseline category
        ## for each feature has no column and correctly stays all-zero)
        selected_columns = [
            f"Location_{location_selected}",
            f"Street_Type_{street_type_selected}",
            f"Furnishing_{furnishing_selected}",
            f"Property_Type_{property_type_selected}",
            f"Has_Pool_{has_pool_selected}",
        ]

        for col in selected_columns:
            if col in df_input.columns:
                df_input[col] = 1

        ## Predict
        predicted_price = model.predict(df_input)[0]

        ## Build a "what affects your price" breakdown from the model coefficients.
        ## Each feature's contribution = coefficient x its input value.
        ## For dummy (one-hot) columns this is just the coefficient itself (since value is 0 or 1).
        contributions = df_input.iloc[0] * model.coef_
        base_price = model.intercept_

        breakdown_df = pd.DataFrame({
            'Feature': contributions.index,
            'Contribution (₹)': contributions.values
        })
        ## Only show features that actually affected this specific prediction
        breakdown_df = breakdown_df[breakdown_df['Contribution (₹)'] != 0]
        breakdown_df = breakdown_df.sort_values(by='Contribution (₹)', key=abs, ascending=False).reset_index(drop=True)

    st.success("Prediction complete!")
    st.metric(label="Estimated House Price", value=f"₹{predicted_price:,.2f}")

    with st.expander("What affects this price?"):
        st.write(f"Base price (model intercept): ₹{base_price:,.2f}")
        st.write("Each feature below adds to or subtracts from that base price:")
        display_df = breakdown_df.copy()
        display_df['Contribution (₹)'] = display_df['Contribution (₹)'].map(lambda x: f"{x:,.2f}")
        st.dataframe(display_df, use_container_width=True, hide_index=True)