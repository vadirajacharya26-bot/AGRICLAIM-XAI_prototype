
import streamlit as st
from PIL import Image
import os
import json
import numpy as np
import rasterio
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from rasterio.io import MemoryFile
from model import UNet

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AgriClaim-XAI",
    page_icon="🌾",
    layout="wide"
)

PROJECT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS = os.path.join(PROJECT, "outputs")
MODEL_PATH = os.path.join(PROJECT, "models", "best_unet.pth")
NORMALIZATION_PATH = os.path.join(PROJECT, "normalization.json")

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

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    device = torch.device("cpu")

    model = UNet(in_channels=28)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    with open(NORMALIZATION_PATH) as f:
        stats = json.load(f)

    return model, stats, device


# --------------------------------------------------
# READ GEOTIFF
# --------------------------------------------------

def read_geotiff(uploaded_file):

    with MemoryFile(uploaded_file.getvalue()) as memfile:

        with memfile.open() as src:

            image = src.read().astype(np.float32)

    return image


# --------------------------------------------------
# PREPROCESS SATELLITE IMAGES
# --------------------------------------------------

def preprocess_images(
    s2_pre_file,
    s2_post_file,
    s1_pre_file,
    s1_post_file,
    stats
):

    s2_pre = read_geotiff(s2_pre_file)
    s2_post = read_geotiff(s2_post_file)
    s1_pre = read_geotiff(s1_pre_file)
    s1_post = read_geotiff(s1_post_file)

    # Check channel counts
    if (
        s2_pre.shape[0] != 12 or
        s2_post.shape[0] != 12 or
        s1_pre.shape[0] != 2 or
        s1_post.shape[0] != 2
    ):
        raise ValueError(
            "Incorrect channel counts. Expected 12, 12, 2, 2."
        )

    # Check spatial dimensions
    shapes = [
        s2_pre.shape[1:],
        s2_post.shape[1:],
        s1_pre.shape[1:],
        s1_post.shape[1:]
    ]

    if len(set(shapes)) != 1:
        raise ValueError(
            "All four GeoTIFFs must have matching image dimensions."
        )

    # Sentinel-2 scaling (same as training)
    s2_pre[:11] /= 10000.0
    s2_post[:11] /= 10000.0

    # Sentinel-1 normalization (same as training)
    s1_pre[0] = (
        s1_pre[0] - stats["s1_pre_VV"]["mean"]
    ) / stats["s1_pre_VV"]["std"]

    s1_pre[1] = (
        s1_pre[1] - stats["s1_pre_VH"]["mean"]
    ) / stats["s1_pre_VH"]["std"]

    s1_post[0] = (
        s1_post[0] - stats["s1_post_VV"]["mean"]
    ) / stats["s1_post_VV"]["std"]

    s1_post[1] = (
        s1_post[1] - stats["s1_post_VH"]["mean"]
    ) / stats["s1_post_VH"]["std"]

    # Combine 28 channels in training order
    image = np.concatenate(
        [s2_pre, s2_post, s1_pre, s1_post],
        axis=0
    )

    if image.shape[0] != 28:
        raise ValueError("Model input must contain 28 channels.")

    if not np.isfinite(image).all():
        raise ValueError(
            "Input contains invalid or missing pixel values."
        )

    # Convert to tensor
    image = torch.from_numpy(image.copy()).unsqueeze(0)

    # Resize to training size
    image = F.interpolate(
        image,
        size=(256, 256),
        mode="bilinear",
        align_corners=False
    )

    return image


# --------------------------------------------------
# NAVIGATION
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Home",
        "Model Results",
        "Live Flood Prediction",
        "Explainable AI",
        "About"
    ]
)

# --------------------------------------------------
# HOME
# --------------------------------------------------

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
        "imagery to identify areas predicted as flooded."
    )

# --------------------------------------------------
# MODEL RESULTS
# --------------------------------------------------

elif page == "Model Results":

    st.header("Flood Prediction Results")

    image_path = os.path.join(
        OUTPUTS,
        "flood_prediction_comparison.png"
    )

    if os.path.exists(image_path):

        st.image(
            Image.open(image_path),
            caption="Flood Prediction Comparison",
            use_container_width=True
        )

    else:
        st.warning("Prediction image is not available.")

# --------------------------------------------------
# LIVE FLOOD PREDICTION
# --------------------------------------------------

elif page == "Live Flood Prediction":

    st.header("Live Satellite Flood Prediction")

    st.write(
        "Upload four compatible satellite GeoTIFF files "
        "to generate a flood-segmentation prediction."
    )

    st.warning(
        "All files must use the same band order, units, "
        "spatial dimensions and preprocessing conventions "
        "as the training dataset."
    )

    s2_pre_file = st.file_uploader(
        "1. Sentinel-2 Pre-event (12 bands)",
        type=["tif", "tiff"],
        key="s2pre"
    )

    s2_post_file = st.file_uploader(
        "2. Sentinel-2 Post-event (12 bands)",
        type=["tif", "tiff"],
        key="s2post"
    )

    s1_pre_file = st.file_uploader(
        "3. Sentinel-1 Pre-event (2 bands)",
        type=["tif", "tiff"],
        key="s1pre"
    )

    s1_post_file = st.file_uploader(
        "4. Sentinel-1 Post-event (2 bands)",
        type=["tif", "tiff"],
        key="s1post"
    )

    if st.button("Run Flood Prediction", type="primary"):

        if not all([
            s2_pre_file,
            s2_post_file,
            s1_pre_file,
            s1_post_file
        ]):

            st.error("Please upload all four satellite files.")

        elif not all([
            os.path.exists(MODEL_PATH),
            os.path.exists(NORMALIZATION_PATH)
        ]):

            st.error(
                "Model checkpoint or normalization file is missing."
            )

        else:

            try:

                with st.spinner("Loading trained model..."):

                    model, stats, device = load_model()

                with st.spinner("Processing satellite images..."):

                    image = preprocess_images(
                        s2_pre_file,
                        s2_post_file,
                        s1_pre_file,
                        s1_post_file,
                        stats
                    )

                with st.spinner("Generating flood prediction..."):

                    with torch.no_grad():

                        image = image.to(device)

                        logits = model(image)

                        probability = torch.sigmoid(logits)

                        prediction = (
                            probability >= 0.5
                        ).float()

                probability_map = (
                    probability.squeeze().cpu().numpy()
                )

                mask = (
                    prediction.squeeze().cpu().numpy()
                )

                predicted_percentage = (
                    np.mean(mask) * 100
                )

                st.success("Prediction completed!")

                st.subheader("Flood Segmentation Mask")

                st.image(
                    (mask * 255).astype(np.uint8),
                    caption="Predicted Flood Mask",
                    clamp=True,
                    use_container_width=True
                )

                st.subheader("Prediction Probability Map")

                fig, ax = plt.subplots(figsize=(8, 6))

                result = ax.imshow(
                    probability_map,
                    cmap="jet",
                    vmin=0,
                    vmax=1
                )

                ax.set_title("Flood Prediction Probability")
                ax.axis("off")

                fig.colorbar(
                    result,
                    ax=ax,
                    label="Flood Probability"
                )

                st.pyplot(fig)
                plt.close(fig)

                st.metric(
                    "Predicted Flood Pixels",
                    f"{predicted_percentage:.2f}%"
                )

                st.caption(
                    "This percentage represents predicted flood "
                    "pixels in the resized image, not verified "
                    "cropland loss or insurance damage."
                )

            except Exception as e:

                st.error(
                    "Prediction failed. Please check your input files."
                )

                st.exception(e)

# --------------------------------------------------
# EXPLAINABLE AI
# --------------------------------------------------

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

# --------------------------------------------------
# ABOUT
# --------------------------------------------------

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

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AgriClaim-XAI | M.Tech Artificial Intelligence Project"
)

