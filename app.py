
import streamlit as st
import os
import json
import io
import numpy as np
import rasterio
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image
from rasterio.io import MemoryFile
from model import UNet


# --------------------------------------------------
# 1. APPLICATION SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="AgriClaim-XAI",
    page_icon="🌾",
    layout="wide"
)

PROJECT = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    PROJECT, "models", "best_unet.pth"
)

NORMALIZATION_PATH = os.path.join(
    PROJECT, "normalization.json"
)

OUTPUTS = os.path.join(PROJECT, "outputs")

DEVICE = torch.device("cpu")


# --------------------------------------------------
# 2. LOAD MODEL AND NORMALIZATION SETTINGS
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Model file not found: models/best_unet.pth"
        )

    if not os.path.exists(NORMALIZATION_PATH):
        raise FileNotFoundError(
            "normalization.json file not found."
        )

    model = UNet(in_channels=28).to(DEVICE)

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE
        )

    model.load_state_dict(checkpoint)
    model.eval()

    with open(NORMALIZATION_PATH, "r") as file:
        normalization = json.load(file)

    return model, normalization


# --------------------------------------------------
# 3. READ GEOTIFF FILE
# --------------------------------------------------

def read_geotiff(uploaded_file):

    if uploaded_file is None:
        raise ValueError("Please upload all four GeoTIFF files.")

    file_bytes = uploaded_file.getvalue()

    if not file_bytes:
        raise ValueError(
            f"{uploaded_file.name} is empty."
        )

    with MemoryFile(file_bytes) as memory_file:

        with memory_file.open() as src:

            if src.count == 0:
                raise ValueError(
                    f"No raster bands found in {uploaded_file.name}."
                )

            # Read raster and detect NoData pixels
            raster = src.read(masked=True)

            if np.ma.getmaskarray(raster).any():
                raise ValueError(
                    f"{uploaded_file.name} contains NoData pixels. "
                    "Please upload a complete, valid raster."
                )

            image = np.asarray(
                raster.filled(np.nan),
                dtype=np.float32
            )

            if not np.isfinite(image).all():
                raise ValueError(
                    f"{uploaded_file.name} contains invalid values."
                )

            metadata = {
                "crs": src.crs,
                "transform": src.transform,
                "height": src.height,
                "width": src.width
            }

    return image, metadata


# --------------------------------------------------
# 4. CHECK GEOGRAPHIC ALIGNMENT
# --------------------------------------------------

def check_alignment(metadata_list):

    reference = metadata_list[0]

    if reference["crs"] is None:
        raise ValueError(
            "The uploaded rasters must contain CRS information."
        )

    for index, metadata in enumerate(metadata_list[1:], start=2):

        if metadata["crs"] != reference["crs"]:
            raise ValueError(
                "The four rasters have different coordinate systems (CRS). "
                "Please align them before uploading."
            )

        if (
            metadata["height"] != reference["height"]
            or metadata["width"] != reference["width"]
        ):
            raise ValueError(
                "The four rasters have different dimensions."
            )

        if not metadata["transform"].almost_equals(
            reference["transform"],
            precision=1e-8
        ):
            raise ValueError(
                "The four rasters are not spatially aligned. "
                "Their geographic transforms are different."
            )


# --------------------------------------------------
# 5. GET NORMALIZATION VALUES
# --------------------------------------------------

def get_normalization_value(settings, band_name, value_type):

    # Supported format:
    # {
    #   "s1_pre_VV": {"mean": ..., "std": ...},
    #   "s1_pre_VH": {"mean": ..., "std": ...},
    #   "s1_post_VV": {"mean": ..., "std": ...},
    #   "s1_post_VH": {"mean": ..., "std": ...}
    # }

    if band_name in settings:

        band_settings = settings[band_name]

        if isinstance(band_settings, dict):
            if value_type in band_settings:
                return float(band_settings[value_type])

    # Also support flat keys such as s1_pre_VV_mean
    flat_key = band_name + "_" + value_type

    if flat_key in settings:
        return float(settings[flat_key])

    raise ValueError(
        f"Missing '{value_type}' for '{band_name}' "
        "in normalization.json."
    )


# --------------------------------------------------
# 6. PREPROCESS INPUT IMAGES
# --------------------------------------------------

def preprocess_images(
    s2_pre,
    s2_post,
    s1_pre,
    s1_post,
    normalization
):

    # Check channel counts
    if s2_pre.shape[0] != 12:
        raise ValueError("Sentinel-2 pre image must have 12 bands.")

    if s2_post.shape[0] != 12:
        raise ValueError("Sentinel-2 post image must have 12 bands.")

    if s1_pre.shape[0] != 2:
        raise ValueError("Sentinel-1 pre image must have 2 bands.")

    if s1_post.shape[0] != 2:
        raise ValueError("Sentinel-1 post image must have 2 bands.")

    # Check dimensions
    images = [s2_pre, s2_post, s1_pre, s1_post]

    reference_shape = images[0].shape[1:]

    for image in images:

        if image.shape[1:] != reference_shape:
            raise ValueError(
                "All uploaded images must have matching dimensions."
            )

        if not np.isfinite(image).all():
            raise ValueError(
                "Input image contains invalid values."
            )

    # Sentinel-2 scaling
    s2_pre = s2_pre.copy()
    s2_post = s2_post.copy()

    s2_pre[:11] = s2_pre[:11] / 10000.0
    s2_post[:11] = s2_post[:11] / 10000.0

    # Sentinel-1 normalization
    s1_pre = s1_pre.copy()
    s1_post = s1_post.copy()

    band_settings = [
        ("s1_pre_VV", s1_pre, 0),
        ("s1_pre_VH", s1_pre, 1),
        ("s1_post_VV", s1_post, 0),
        ("s1_post_VH", s1_post, 1)
    ]

    for band_name, image, channel in band_settings:

        mean = get_normalization_value(
            normalization,
            band_name,
            "mean"
        )

        std = get_normalization_value(
            normalization,
            band_name,
            "std"
        )

        if std <= 0:
            raise ValueError(
                f"Invalid standard deviation for {band_name}."
            )

        image[channel] = (
            image[channel] - mean
        ) / std

    # Combine 28 channels
    combined = np.concatenate(
        [s2_pre, s2_post, s1_pre, s1_post],
        axis=0
    )

    if combined.shape[0] != 28:
        raise ValueError(
            "Expected 28 input channels."
        )

    if not np.isfinite(combined).all():
        raise ValueError(
            "Preprocessed image contains invalid values."
        )

    # Convert to PyTorch tensor
    tensor = torch.from_numpy(
        combined.astype(np.float32)
    ).unsqueeze(0)

    # Resize to model input size
    tensor = F.interpolate(
        tensor,
        size=(256, 256),
        mode="bilinear",
        align_corners=False
    )

    return tensor.to(DEVICE)


# --------------------------------------------------
# 7. APPLICATION HEADER
# --------------------------------------------------

st.title("🌾 AgriClaim-XAI")

st.write(
    "Explainable AI Framework for Satellite-Based "
    "Flood Damage Assessment"
)

st.caption(
    "Research prototype: flood segmentation using "
    "Sentinel-1 and Sentinel-2 satellite imagery."
)

st.divider()


# --------------------------------------------------
# 8. NAVIGATION
# --------------------------------------------------

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Model Results",
        "Live Flood Prediction",
        "Explainable AI",
        "About"
    ]
)


# --------------------------------------------------
# 9. HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.header("Project Overview")

    st.write(
        "AgriClaim-XAI is an explainable AI research prototype "
        "developed for satellite-based flood damage assessment."
    )

    st.write(
        "The system uses a U-Net deep learning model to identify "
        "potential flooded regions from pre-event and post-event "
        "satellite images."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Input Channels", "28")
    col2.metric("Model", "U-Net")
    col3.metric("Input Size", "256 × 256")

    st.subheader("Main Features")

    st.markdown(
        """
        - Sentinel-1 and Sentinel-2 satellite inputs
        - Flood segmentation using U-Net
        - Flood probability visualization
        - Explainability using Grad-CAM
        - Occlusion Sensitivity analysis
        """
    )


# --------------------------------------------------
# 10. MODEL RESULTS PAGE
# --------------------------------------------------

elif page == "Model Results":

    st.header("Model Evaluation Results")

    st.write(
        "The following metrics were obtained during "
        "the project's test evaluation."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Dice Score", "0.7339")
    col2.metric("IoU Score", "0.5796")
    col3.metric("Precision", "0.7344")

    col4, col5 = st.columns(2)

    col4.metric("Recall", "0.7334")
    col5.metric("Test Loss", "0.3336")

    st.info(
        "These are pixel-level flood segmentation metrics. "
        "They do not represent insurance claim accuracy "
        "or verified crop loss."
    )

    st.subheader("Sample Prediction")

    sample_path = os.path.join(
        OUTPUTS,
        "flood_prediction_sample.png"
    )

    comparison_path = os.path.join(
        OUTPUTS,
        "flood_prediction_comparison.png"
    )

    if os.path.exists(sample_path):
        st.image(
            sample_path,
            caption="Sample flood prediction",
            use_container_width=True
        )

    if os.path.exists(comparison_path):
        st.image(
            comparison_path,
            caption="Flood prediction comparison",
            use_container_width=True
        )


# --------------------------------------------------
# 11. LIVE FLOOD PREDICTION PAGE
# --------------------------------------------------

elif page == "Live Flood Prediction":

    st.header("Live Flood Prediction")

    st.write(
        "Upload four aligned GeoTIFF satellite images "
        "to generate a flood segmentation prediction."
    )

    st.warning(
        "Use images prepared with the same band order, units, "
        "geographic grid and preprocessing conventions as "
        "the training dataset."
    )

    st.subheader("Upload Satellite Images")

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

    predict_button = st.button(
        "Generate Flood Prediction",
        type="primary"
    )

    if predict_button:

        uploaded_files = [
            s2_pre_file,
            s2_post_file,
            s1_pre_file,
            s1_post_file
        ]

        if any(file is None for file in uploaded_files):

            st.error(
                "Please upload all four GeoTIFF files."
            )

        else:

            try:

                with st.spinner(
                    "Reading and validating satellite images..."
                ):

                    s2_pre, meta_s2_pre = read_geotiff(
                        s2_pre_file
                    )

                    s2_post, meta_s2_post = read_geotiff(
                        s2_post_file
                    )

                    s1_pre, meta_s1_pre = read_geotiff(
                        s1_pre_file
                    )

                    s1_post, meta_s1_post = read_geotiff(
                        s1_post_file
                    )

                    check_alignment([
                        meta_s2_pre,
                        meta_s2_post,
                        meta_s1_pre,
                        meta_s1_post
                    ])

                with st.spinner(
                    "Loading model and generating prediction..."
                ):

                    model, normalization = load_model()

                    input_tensor = preprocess_images(
                        s2_pre,
                        s2_post,
                        s1_pre,
                        s1_post,
                        normalization
                    )

                    with torch.no_grad():

                        logits = model(input_tensor)

                        probability = torch.sigmoid(logits)

                    probability_map = (
                        probability.squeeze().cpu().numpy()
                    )

                    if not np.isfinite(probability_map).all():
                        raise ValueError(
                            "Model produced invalid prediction values."
                        )

                    predicted_mask = (
                        probability_map >= 0.5
                    ).astype(np.uint8)

                st.success(
                    "Flood prediction generated successfully."
                )

                st.subheader("Prediction Results")

                col1, col2 = st.columns(2)

                with col1:

                    st.image(
                        predicted_mask * 255,
                        caption="Predicted Flood Mask",
                        clamp=True,
                        use_container_width=True
                    )

                with col2:

                    fig, ax = plt.subplots()

                    image_plot = ax.imshow(
                        probability_map,
                        cmap="jet",
                        vmin=0,
                        vmax=1
                    )

                    ax.set_title("Flood Probability Map")
                    ax.axis("off")

                    fig.colorbar(
                        image_plot,
                        ax=ax,
                        fraction=0.046,
                        pad=0.04
                    )

                    st.pyplot(fig)
                    plt.close(fig)

                # Calculate predicted positive pixel percentage
                predicted_percentage = (
                    np.mean(predicted_mask) * 100
                )

                st.metric(
                    "Predicted Flood Pixels",
                    f"{predicted_percentage:.2f}%"
                )

                st.caption(
                    "This percentage represents pixels predicted "
                    "as flood in the uploaded image. It is not a "
                    "verified crop-damage percentage or financial loss."
                )

                # Download prediction mask
                mask_image = Image.fromarray(
                    predicted_mask * 255
                )

                download_buffer = io.BytesIO()

                mask_image.save(
                    download_buffer,
                    format="PNG"
                )

                st.download_button(
                    label="Download Flood Prediction Mask",
                    data=download_buffer.getvalue(),
                    file_name="agriclaim_flood_prediction.png",
                    mime="image/png"
                )

            except Exception as error:

                st.error(
                    f"Prediction could not be completed: {error}"
                )


# --------------------------------------------------
# 12. EXPLAINABLE AI PAGE
# --------------------------------------------------

elif page == "Explainable AI":

    st.header("Explainable AI Analysis")

    st.write(
        "This page displays previously generated explainability "
        "results for the trained flood segmentation model."
    )

    xai_images = [
        (
            "Grad-CAM Heatmap",
            "gradcam_heatmap.png"
        ),
        (
            "Occlusion Sensitivity",
            "occlusion_heatmap.png"
        ),
        (
            "Combined XAI Comparison",
            "combined_xai_comparison.png"
        )
    ]

    for title, filename in xai_images:

        image_path = os.path.join(
            OUTPUTS,
            filename
        )

        st.subheader(title)

        if os.path.exists(image_path):

            st.image(
                image_path,
                use_container_width=True
            )

        else:

            st.info(
                f"{filename} is not available in the outputs folder."
            )

    st.caption(
        "These are saved sample explanations. "
        "They are not generated dynamically for each new upload."
    )


# --------------------------------------------------
# 13. ABOUT PAGE
# --------------------------------------------------

elif page == "About":

    st.header("About AgriClaim-XAI")

    st.write(
        "AgriClaim-XAI is a research prototype focused on "
        "explainable satellite-based flood segmentation."
    )

    st.subheader("Technology Stack")

    st.markdown(
        """
        - Python
        - PyTorch
        - U-Net
        - Sentinel-1 SAR imagery
        - Sentinel-2 multispectral imagery
        - Rasterio
        - Streamlit
        - Grad-CAM
        - Occlusion Sensitivity
        """
    )

    st.subheader("Current Scope")

    st.write(
        "The implemented deep learning component predicts "
        "potential flooded pixels from satellite imagery."
    )

    st.warning(
        "This prototype does not currently implement automatic "
        "insurance claim approval, fraud detection, GPS verification, "
        "weather validation, or financial loss calculation."
    )

    st.write(
        "Model predictions should be reviewed and independently "
        "validated before being used for real-world decisions."
    )

    st.divider()

    st.caption(
        "AgriClaim-XAI | Explainable AI Research Prototype"
    )
