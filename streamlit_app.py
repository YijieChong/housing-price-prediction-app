import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Housing Price Predictor", layout="wide")

model = joblib.load('best_model_linear_regression.pkl')

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(to bottom right, #eef6f2, #dbeee6);
    }
    .stApp, .stApp p, .stApp label, .stApp span, .stApp div {
        color: #1f3d33;
    }
    .stApp h1, .stApp h2, .stApp h3 {
        color: #16332a;
    }
    [data-testid="stMetricValue"] {
        color: #16332a;
        font-size: 2.6rem;
    }
    [data-testid="stMetricLabel"] {
        color: #1f3d33;
    }
    .block-container {
        padding-top: 2rem;
        max-width: 1100px;
    }
    hr {
        margin: 0.6rem 0 1.2rem 0;
        border: none;
        border-top: 1px solid #a9d3c4;
    }
    .stButton > button {
        background-color: #1d3557;
        border: none;
        font-weight: 600;
        padding: 0.6rem 1rem;
    }
    .stButton > button,
    .stButton > button p,
    .stButton > button span,
    .stButton > button div {
        color: #ffffff !important;
    }
    .stButton > button:hover {
        background-color: #16294a;
    }
    .stButton > button:active {
        background-color: #101f38;
    }
    div[data-testid="stExpander"] {
        background-color: #eef6f2;
        border: 1px solid #a9d3c4;
        border-radius: 8px;
    }
    div[data-testid="stExpander"] summary {
        background-color: #d9ede4;
        color: #16332a !important;
    }
    div[data-testid="stExpander"] summary p {
        color: #16332a !important;
        font-weight: 600;
    }
    div[data-testid="stDataFrame"] {
        background-color: #ffffff;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff;
        border-radius: 12px;
        padding: 1.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("Housing Price Predictor")
st.write("Fill in the property details below to get an estimated price.")
st.divider()

locations = ['Delhi', 'Gurugram', 'Indore', 'Jaipur', 'Kanpur', 'Lucknow', 'Noida', 'Prayagraj']
street_types = ['Corner Plot', 'Gated Society', 'Highway Facing', 'Main Road', 'Residential Lane']
furnishing_types = ['Furnished', 'Semi-Furnished', 'Unfurnished']
property_types = ['Apartment', 'Duplex', 'Independent House', 'Villa']
pool_options = ['No', 'Yes']

left_col, right_col = st.columns([1.1, 1], gap="large")

with left_col:
    with st.container(border=True):
        st.subheader("Basic Details")
        col1, col2 = st.columns(2)
        with col1:
            location_selected = st.selectbox("Location", locations)
            property_type_selected = st.selectbox("Property Type", property_types)
        with col2:
            street_type_selected = st.selectbox("Street Type", street_types)
            furnishing_selected = st.selectbox("Furnishing", furnishing_types)

        has_pool_selected = st.radio("Has Pool?", pool_options, horizontal=True)

        st.subheader("Size & Specifications")
        area_sqft_selected = st.slider("Area (sqft)", min_value=700, max_value=10000, value=2000, step=50)
        rooms_selected = st.slider("Number of Rooms", min_value=2, max_value=7, value=3)
        build_year_selected = st.slider("Build Year", min_value=1985, max_value=2024, value=2010)

        predict_clicked = st.button("Predict House Price", use_container_width=True)

with right_col:
    with st.container(border=True):
        st.subheader("Estimated Price")

        if predict_clicked:
            with st.spinner("Calculating..."):
                df_input = pd.DataFrame({
                    'Area_SqFt': [area_sqft_selected],
                    'Rooms': [rooms_selected],
                    'Build_Year': [build_year_selected],
                })

                df_input = df_input.reindex(columns=model.feature_names_in_, fill_value=0)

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

                predicted_price = model.predict(df_input)[0]

                feature_means = {
                    'Area_SqFt': 2237.48,
                    'Rooms': 4.57,
                    'Build_Year': 2005.08,
                }

                reference_input = pd.DataFrame(0, index=[0], columns=model.feature_names_in_)
                for col, mean_val in feature_means.items():
                    reference_input[col] = mean_val

                base_price = model.predict(reference_input)[0]
                contributions = (df_input.iloc[0] - reference_input.iloc[0]) * model.coef_

                breakdown_df = pd.DataFrame({
                    'Feature': contributions.index,
                    'Contribution (₹)': contributions.values
                })
                breakdown_df = breakdown_df[breakdown_df['Contribution (₹)'] != 0]
                breakdown_df = breakdown_df.sort_values(by='Contribution (₹)', key=abs, ascending=False).reset_index(drop=True)

            st.success("Prediction complete!")
            st.metric(label="Estimated House Price", value=f"₹{predicted_price:,.2f}")

            with st.expander("What affects this price?"):
                st.write(f"Baseline estimate (average-sized, average-year house, no special features): ₹{base_price:,.2f}")
                st.write("Each feature below shows how this house differs from that baseline, and its effect on price:")
                display_df = breakdown_df.copy()
                display_df['Contribution (₹)'] = display_df['Contribution (₹)'].map(lambda x: f"{x:,.2f}")
                st.dataframe(display_df, use_container_width=True, hide_index=True)
        else:
            st.write("Fill in the details on the left and click Predict to see your estimate here.")