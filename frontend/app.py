
import os
import streamlit as st
import requests
import pandas as pd
from PIL import Image, UnidentifiedImageError
from io import BytesIO
from urllib.parse import urlsplit, urlunsplit

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="ðŸŒ¿",
    layout="wide"
)

# --------------------------------
# FASTAPI BACKEND URL
# --------------------------------

class APIConfigurationError(ValueError):
    pass


def get_api_base_url():
    configured_url = (
        os.environ.get("PLANTVILLAGE_API_BASE_URL")
        or os.environ.get("VITE_API_BASE_URL")
        or ""
    ).strip()

    if not configured_url:
        raise APIConfigurationError(
            "The backend URL is not configured. Set "
            "PLANTVILLAGE_API_BASE_URL to your FastAPI base URL."
        )

    parsed_url = urlsplit(configured_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
        raise APIConfigurationError(
            "The backend URL must be a valid http:// or https:// URL."
        )

    if (
        parsed_url.username
        or parsed_url.password
        or parsed_url.query
        or parsed_url.fragment
    ):
        raise APIConfigurationError(
            "The backend URL must not include credentials, a query, or a fragment."
        )

    is_local = parsed_url.hostname.lower() in {
        "localhost",
        "127.0.0.1",
        "::1",
    }
    if parsed_url.scheme != "https" and not is_local:
        raise APIConfigurationError(
            "Use HTTPS for a public backend URL. HTTP is allowed only for local testing."
        )

    return urlunsplit(
        (parsed_url.scheme, parsed_url.netloc, parsed_url.path.rstrip("/"), "", "")
    )


def get_api_url(endpoint):
    return f"{get_api_base_url()}/{endpoint.lstrip('/')}"


def clear_prediction_upload():
    st.session_state["prediction_upload_version"] += 1

# --------------------------------
# HELPER FUNCTION
# --------------------------------

def get_api_data(endpoint):
    response = requests.get(
        get_api_url(endpoint),
        timeout=30
    )
    response.raise_for_status()
    return response.json()


# --------------------------------
# PAGE HEADER
# --------------------------------

st.title("🌿 Plant Disease Detection")
st.write(
    "CNN-based plant disease prediction, "
    "prediction history and analytics dashboard."
)

st.divider()

# --------------------------------
# CHECK BACKEND CONNECTION
# --------------------------------

try:
    backend_status = get_api_data("")

    if backend_status.get("model_loaded"):
        st.sidebar.success("FastAPI Backend Connected")
    else:
        st.sidebar.warning("CNN Model is not loaded")

except APIConfigurationError as error:
    st.error(str(error))
    st.code(
        '$env:PLANTVILLAGE_API_BASE_URL = "http://127.0.0.1:8000"\n'
        "streamlit run frontend/app.py"
    )
    st.stop()

except requests.exceptions.RequestException as error:
    st.error(
        f"Cannot connect to the FastAPI backend: {error}"
    )
    st.code(
        '$env:PLANTVILLAGE_API_BASE_URL = "http://127.0.0.1:8000"\n'
        "uvicorn backend.main:app --reload"
    )
    st.stop()


# --------------------------------
# NAVIGATION
# --------------------------------

prediction_tab, history_tab, analytics_tab = st.tabs(
    ["🔍 Prediction", "📋 History", "📊 Analytics"]
)


# ================================================
# 1. PREDICTION SECTION
# ================================================

with prediction_tab:

    st.header("Plant Disease Prediction")

    st.session_state.setdefault("prediction_upload_version", 0)
    uploaded_file = st.file_uploader(
        "Upload a plant leaf image",
        type=["jpg", "jpeg", "png"],
        key=f"prediction_upload_{st.session_state['prediction_upload_version']}"
    )

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()
        try:
            with Image.open(BytesIO(image_bytes)) as uploaded_image:
                uploaded_image.verify()
            image = Image.open(BytesIO(image_bytes)).convert("RGB")
        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            Image.DecompressionBombError
        ):
            image = None
            st.error("This file is not a valid JPG, JPEG, or PNG image.")

        st.button(
            "Choose Another",
            key="choose_another",
            on_click=clear_prediction_upload
        )

        if image is not None:
            st.subheader("Uploaded Plant Image")

            st.image(
                image,
                caption=uploaded_file.name,
                width=350
            )

            if st.button(
                "Predict Disease",
                type="primary",
                key="predict_button"
            ):

                with st.spinner("Analyzing plant image..."):

                    try:
                        file_data = {
                            "file": (
                                uploaded_file.name,
                                image_bytes,
                                uploaded_file.type or "image/jpeg"
                            )
                        }

                        response = requests.post(
                            get_api_url("predict"),
                            files=file_data,
                            timeout=120
                        )

                        response.raise_for_status()

                        result = response.json()
                        if not isinstance(result, dict):
                            raise ValueError(
                                "The prediction API returned an invalid response."
                            )

                        disease = result.get("predicted_class")
                        if not isinstance(disease, str) or not disease.strip():
                            raise ValueError(
                                "The prediction API response is missing predicted_class."
                            )

                        try:
                            confidence = float(result["confidence"])
                        except (KeyError, TypeError, ValueError) as error:
                            raise ValueError(
                                "The prediction API response has an invalid confidence score."
                            ) from error

                        if not 0 <= confidence <= 100:
                            raise ValueError(
                                "The prediction API confidence must be between 0 and 100."
                            )

                        st.success("Prediction successful!")

                        st.subheader("Prediction Result")

                        st.write("**Prediction ID:**")
                        st.write(result.get("prediction_id", "Not provided"))

                        st.write("**Predicted Disease:**")
                        st.success(disease.replace("_", " "))

                        st.write("**Confidence:**")

                        st.progress(confidence / 100)

                        st.write(f"{confidence:.2f}%")

                        if "healthy" in disease.lower():
                            st.success("The plant is classified as healthy.")
                        else:
                            st.warning(
                                "The plant is classified as having a disease."
                            )

                        st.subheader("All Class Probabilities")

                        probabilities = result.get("probabilities", {})
                        if isinstance(probabilities, dict):
                            for class_name, probability in probabilities.items():
                                st.write(
                                    f"{class_name.replace('_', ' ')}: "
                                    f"{float(probability):.2f}%"
                                )

                        st.info(
                            "This prediction has been saved "
                            "in the prediction history."
                        )

                    except APIConfigurationError as error:
                        st.error(str(error))

                    except requests.exceptions.RequestException as error:
                        st.error(f"Prediction API error: {error}")

                        if getattr(error, "response", None) is not None:
                            st.code(error.response.text)

                    except (ValueError, KeyError) as error:
                        st.error(f"Prediction failed: {error}")

    else:
        st.info("Upload a plant leaf image to start prediction.")


# ================================================
# 2. PREDICTION HISTORY SECTION
# ================================================

with history_tab:

    st.header("📋 Prediction History")

    if st.button("Refresh History", key="refresh_history"):

        st.rerun()

    try:

        history_data = get_api_data("history")

        history_records = history_data.get("history", [])

        st.metric(
            "Total Predictions",
            history_data.get("total_records", 0)
        )

        if history_records:

            history_table = []

            for record in history_records:

                history_table.append({
                    "ID": record["id"],
                    "Image Name": record["filename"],
                    "Predicted Disease": record["predicted_class"].replace(
                        "_", " "
                    ),
                    "Confidence (%)": round(
                        float(record["confidence"]), 2
                    ),
                    "Date & Time": record["created_at"]
                })

            st.dataframe(
                pd.DataFrame(history_table),
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info(
                "No prediction history found. "
                "Upload an image and make a prediction first."
            )

    except requests.exceptions.RequestException as error:

        st.error(f"Unable to load prediction history: {error}")



# ================================================
# 3. ANALYTICS SECTION
# ================================================

with analytics_tab:

    st.header("📊 Prediction Analytics")

    st.caption(
        "Overview of plant disease predictions made by the CNN model."
    )

    if st.button("Refresh Analytics", key="refresh_analytics"):
        st.rerun()

    try:

        analytics = get_api_data("analytics")

        total_predictions = int(
            analytics.get("total_predictions", 0)
        )

        average_confidence = float(
            analytics.get("average_confidence", 0)
        )

        disease_distribution = analytics.get(
            "disease_distribution", []
        )

        # Prepare disease statistics

        records = []

        for item in disease_distribution:

            disease = item.get(
                "predicted_class", "Unknown"
            )

            count = int(item.get("count", 0))

            records.append({
                "Disease": disease.replace("_", " "),
                "Predictions": count
            })

        chart_data = pd.DataFrame(records)

        disease_types = len(chart_data)

        # Find most common disease

        if not chart_data.empty:

            most_common = chart_data.loc[
                chart_data["Predictions"].idxmax(),
                "Disease"
            ]

            total_in_distribution = int(
                chart_data["Predictions"].sum()
            )

            if total_in_distribution > 0:

                chart_data["Percentage"] = (
                    chart_data["Predictions"]
                    / total_in_distribution * 100
                ).round(2)

            else:
                chart_data["Percentage"] = 0.0

        else:
            most_common = "No data available"

        # --------------------------------
        # KPI DASHBOARD CARDS
        # --------------------------------

        st.divider()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                label="Total Predictions",
                value=total_predictions
            )

        with col2:
            st.metric(
                label="Average Confidence",
                value=f"{average_confidence:.2f}%"
            )

        with col3:
            st.metric(
                label="Disease Types",
                value=disease_types
            )

        st.divider()

        # --------------------------------
        # MOST COMMON DISEASE
        # --------------------------------

        st.subheader("Most Frequently Predicted Disease")

        if not chart_data.empty:

            st.success(
                f"Most common prediction: {most_common}"
            )

        else:
            st.info("No disease predictions available yet.")

        # --------------------------------
        # DISEASE DISTRIBUTION CHART
        # --------------------------------

        st.subheader("Disease Distribution")

        if not chart_data.empty:

            bar_chart_data = chart_data.set_index(
                "Disease"
            )[["Predictions"]]

            st.bar_chart(
                bar_chart_data,
                use_container_width=True
            )

            # --------------------------------
            # DISEASE STATISTICS TABLE
            # --------------------------------

            st.subheader("Detailed Disease Statistics")

            display_data = chart_data.sort_values(
                by="Predictions",
                ascending=False
            ).reset_index(drop=True)

            st.dataframe(
                display_data,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Disease": st.column_config.TextColumn(
                        "Predicted Disease"
                    ),
                    "Predictions": st.column_config.NumberColumn(
                        "Prediction Count",
                        format="%d"
                    ),
                    "Percentage": st.column_config.NumberColumn(
                        "Percentage",
                        format="%.2f%%"
                    )
                }
            )

        else:

            st.info(
                "Make some plant disease predictions "
                "to generate analytics charts."
            )

        st.divider()

        st.caption(
            "Analytics are calculated from saved prediction records."
        )

    except requests.exceptions.RequestException as error:

        st.error(
            f"Unable to load analytics from FastAPI: {error}"
        )

    except Exception as error:

        st.error(f"Analytics error: {error}")


# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "Plant Disease Detection | CNN Deep Learning Project"
)
