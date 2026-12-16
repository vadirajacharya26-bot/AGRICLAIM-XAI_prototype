
import streamlit as st
from PIL import Image
import os

st.set_page_config(
    page_title="AgriClaim-XAI",
    page_icon="🌾",
    layout="wide"
)

st.title("🌾 AgriClaim-XAI")
st.subheader("Explainable AI for Flood Damage Assessment")

st.write(
    "A satellite-based framework for crop flood segmentation "
    "and explainable AI analysis."
)

st.info(
    "Current prototype: Flood-only satellite segmentation "
    "using Sentinel-1 and Sentinel-2 data."
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Home", "Model Results", "Explainable AI", "About"]
)

PROJECT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS = os.path.join(PROJECT, "outputs")

if page == "Home":

    st.header("Project Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Model", "U-Net")
        st.metric("Input Channels", "28")

    with col2:
        st.metric("Image Size", "256 × 256")
        st.metric("Task", "Flood Segmentation")

    st.write(
        "The system uses pre-event and post-event satellite "
        "imagery to identify flooded cropland."
    )

elif page == "Model Results":

    st.header("Flood Prediction Results")

    image_path = os.path.join(
        OUTPUTS, "flood_prediction_comparison.png"
    )

    if os.path.exists(image_path):
        st.image(
            Image.open(image_path),
            caption="Flood Prediction Comparison",
            use_container_width=True
        )
    else:
        st.warning("Prediction image is not available.")

elif page == "Explainable AI":

    st.header("Explainable AI Results")

    files = {
        "Occlusion Sensitivity":
            "occlusion_heatmap.png",
        "Grad-CAM":
            "gradcam_heatmap.png",
        "Combined XAI":
            "combined_xai_comparison.png"
    }

    for title, filename in files.items():

        st.subheader(title)

        image_path = os.path.join(OUTPUTS, filename)

        if os.path.exists(image_path):
            st.image(
                Image.open(image_path),
                use_container_width=True
            )
        else:
            st.warning(title + " image not found.")

elif page == "About":

    st.header("About the Project")

    st.write("""
    AgriClaim-XAI is an explainable multimodal AI research
    prototype for satellite-based flood damage assessment.

    Technologies:
    - Python
    - PyTorch
    - U-Net
    - Sentinel-1 and Sentinel-2
    - Streamlit
    - Grad-CAM
    - Occlusion Sensitivity

    The current implementation demonstrates flood
    segmentation and model explainability. It does not
    automatically verify or approve insurance claims.
    """)

st.divider()

st.caption("AgriClaim-XAI | M.Tech Artificial Intelligence Project")

