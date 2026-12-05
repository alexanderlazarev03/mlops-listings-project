import os

import httpx
import streamlit as st


API_URL = os.getenv(
    "API_URL",
    "http://localhost:8000"
).rstrip("/")


st.set_page_config(
    page_title="Airbnb Price Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("Airbnb Price Prediction")

st.caption(
    "Machine Learning Service | London | Random Forest Log"
)

st.markdown(
    """
    Enter the property characteristics below
    to estimate the rental price.
    """
)


with st.sidebar:

    st.header("Service Information")

    st.write("**Model:** Random Forest Log")
    st.write("**Features:** 10")

    st.metric("Test MAE", "70.43")
    st.metric("Test RMSE", "371.01")
    st.metric("Test R²", "0.3729")

    st.divider()

    st.subheader("API Status")

    try:

        response = httpx.get(
            f"{API_URL}/health",
            timeout=3.0
        )

        response.raise_for_status()

        if response.json().get("model_loaded"):

            st.success("API is available")

        else:

            st.warning("Model is not loaded")

    except (httpx.HTTPError, ValueError):

        st.error("API is unavailable")

    if st.button("Refresh API Status"):

        st.rerun()


with st.form("prediction_form"):

    st.subheader("Property Characteristics")

    col1, col2 = st.columns(2)

    with col1:

        neighbourhood = st.text_input(
            "Neighbourhood",
            value="Kensington and Chelsea"
        )

        property_type = st.text_input(
            "Property type",
            value="Entire rental unit"
        )

        room_type = st.selectbox(
            "Room type",
            [
                "Entire home/apt",
                "Private room",
                "Shared room",
                "Hotel room"
            ]
        )

        accommodates = st.number_input(
            "Number of guests",
            min_value=1,
            value=2,
            step=1
        )

        bedrooms = st.number_input(
            "Number of bedrooms",
            min_value=0,
            value=1,
            step=1
        )

    with col2:

        bathrooms = st.number_input(
            "Number of bathrooms",
            min_value=0.0,
            value=1.0,
            step=0.5
        )

        beds = st.number_input(
            "Number of beds",
            min_value=0,
            value=1,
            step=1
        )

        minimum_nights = st.number_input(
            "Minimum nights",
            min_value=1,
            value=4,
            step=1
        )

        latitude = st.number_input(
            "Latitude",
            min_value=-90.0,
            max_value=90.0,
            value=51.5111,
            format="%.5f"
        )

        longitude = st.number_input(
            "Longitude",
            min_value=-180.0,
            max_value=180.0,
            value=-0.19825,
            format="%.5f"
        )

    submitted = st.form_submit_button(
        "Predict Price",
        type="primary"
    )


if submitted:

    payload = {
        "latitude": float(latitude),
        "longitude": float(longitude),
        "accommodates": int(accommodates),
        "bathrooms": float(bathrooms),
        "bedrooms": float(bedrooms),
        "beds": float(beds),
        "minimum_nights": float(minimum_nights),
        "neighbourhood_cleansed": neighbourhood,
        "property_type": property_type,
        "room_type": room_type
    }

    try:

        with st.spinner("Generating prediction..."):

            response = httpx.post(
                f"{API_URL}/predict",
                json=payload,
                timeout=30.0
            )

            response.raise_for_status()

            prediction = float(
                response.json()["predicted_price"]
            )

        st.divider()

        st.subheader("Prediction Results")

        st.metric(
            label="Predicted rental price",
            value=f"{prediction:,.2f}"
        )

        st.success(
            "Prediction generated successfully."
        )

        with st.expander("Input parameters"):

            st.json(payload)

    except httpx.HTTPStatusError as error:

        st.error(
            f"API error: {error.response.status_code}"
        )

    except httpx.RequestError:

        st.error(
            "Cannot connect to the prediction API. "
            "Please make sure FastAPI is running."
        )

    except (ValueError, KeyError, TypeError):

        st.error("Invalid prediction response.")


st.divider()

st.caption(
    "Airbnb Price Prediction | MLOps Course Project | 2026"
)