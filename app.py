import os
import sys
import json
import tempfile

import streamlit as st
import torch
import numpy as np
import rasterio
import torch.nn.functional as F
import matplotlib.pyplot as plt

PROJECT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT)

from src.model import UNet

st.set_page_config(
    page_title="AgriClaim-XAI",
    page_icon="🌾",
    layout="wide"
)

st.title("🌾 AgriClaim-XAI")
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    ["Home", "Model Results", "Explainable AI",
     "Flood Prediction", "About"]
)

st.info(
    "Experimental flood-segmentation prototype. "
    "Predictions are not insurance claim approvals."
)

if page == "Home":
    st.header("Welcome to AgriClaim-XAI")
    st.subheader("Explainable Satellite-Based Flood Damage Segmentation")

    st.write(
        "AgriClaim-XAI is an experimental AI framework "
        "that uses Sentinel-1 and Sentinel-2 satellite imagery "
        "to identify flood-affected areas."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Model", "U-Net")
    c2.metric("Input Channels", "28")
    c3.metric("Image Size", "256 × 256")

    st.image(
        os.path.join(PROJECT, "outputs/flood_prediction_sample.png"),
        caption="Sample Flood Prediction",
        use_container_width=True
    )

elif page == "Model Results":
    st.header("Model Results")

    st.image(
        os.path.join(PROJECT, "outputs/flood_prediction_comparison.png"),
        caption="Flood Prediction Comparison",
        use_container_width=True
    )

elif page == "Explainable AI":
    st.header("Explainable AI Results")

    st.subheader("Grad-CAM")
    st.image(
        os.path.join(PROJECT, "outputs/gradcam_heatmap.png"),
        use_container_width=True
    )

    st.subheader("Occlusion Sensitivity")
    st.image(
        os.path.join(PROJECT, "outputs/occlusion_heatmap.png"),
        use_container_width=True
    )

    st.subheader("Combined XAI Comparison")
    st.image(
        os.path.join(PROJECT, "outputs/combined_xai_comparison.png"),
        use_container_width=True
    )

elif page == "About":
    st.header("About AgriClaim-XAI")

    st.write("""
    **Project:** AgriClaim-XAI

    **Model:** U-Net

    **Input:** Sentinel-1 and Sentinel-2 satellite imagery

    **Task:** Flood segmentation

    **Explainability:** Grad-CAM and Occlusion Sensitivity

    **Framework:** PyTorch and Streamlit

    This is an experimental flood-segmentation prototype.
    Smartphone-based assessment, fraud detection and automated
    insurance verification remain future development goals.
    """)

elif page == "Flood Prediction":

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    @st.cache_resource
    def load_model():
        model = UNet(in_channels=28).to(DEVICE)

        checkpoint_path = os.path.join(
            PROJECT, "models", "best_unet_finetuned.pth"
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=True
        )

        if "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]

        model.load_state_dict(checkpoint)
        model.eval()
        return model

    def read_tif(uploaded_file):
        with tempfile.NamedTemporaryFile(suffix=".tif") as temp:
            temp.write(uploaded_file.getvalue())
            temp.flush()
            with rasterio.open(temp.name) as src:
                return src.read().astype(np.float32)

    def preprocess(s1_pre, s1_post, s2_pre, s2_post):
        stats_path = os.path.join(
            PROJECT, "config", "normalization.json"
        )

        with open(stats_path) as f:
            stats = json.load(f)

        if (s1_pre.shape[0] != 2 or s1_post.shape[0] != 2
            or s2_pre.shape[0] != 12 or s2_post.shape[0] != 12):
            raise ValueError("Incorrect number of bands in uploaded files.")

        s2_pre[:11] /= 10000.0
        s2_post[:11] /= 10000.0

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

        image = np.concatenate(
            [s2_pre, s2_post, s1_pre, s1_post],
            axis=0
        )

        image = torch.from_numpy(image.copy()).unsqueeze(0)

        image = F.interpolate(
            image,
            size=(256, 256),
            mode="bilinear",
            align_corners=False
        )

        return image.to(DEVICE)

    st.header("Flood Prediction")
    st.write("Upload all four compatible satellite GeoTIFF files.")

    s1_pre_file = st.file_uploader(
        "Sentinel-1 Pre-event (2 bands)", type=["tif", "tiff"]
    )

    s1_post_file = st.file_uploader(
        "Sentinel-1 Post-event (2 bands)", type=["tif", "tiff"]
    )

    s2_pre_file = st.file_uploader(
        "Sentinel-2 Pre-event (12 bands)", type=["tif", "tiff"]
    )

    s2_post_file = st.file_uploader(
        "Sentinel-2 Post-event (12 bands)", type=["tif", "tiff"]
    )

    if st.button("Predict Flood Damage", type="primary"):
        if not all([
            s1_pre_file, s1_post_file,
            s2_pre_file, s2_post_file
        ]):
            st.error("Please upload all four satellite images.")

        else:
            try:
                with st.spinner("Processing satellite images..."):
                    s1_pre = read_tif(s1_pre_file)
                    s1_post = read_tif(s1_post_file)
                    s2_pre = read_tif(s2_pre_file)
                    s2_post = read_tif(s2_post_file)

                    shapes = {
                        s1_pre.shape[1:],
                        s1_post.shape[1:],
                        s2_pre.shape[1:],
                        s2_post.shape[1:]
                    }

                    if len(shapes) != 1:
                        raise ValueError(
                            "All four images must have matching dimensions."
                        )

                    image = preprocess(
                        s1_pre, s1_post, s2_pre, s2_post
                    )

                    model = load_model()

                    with torch.no_grad():
                        logits = model(image)
                        probability = torch.sigmoid(logits)[0, 0]
                        mask = probability >= 0.5

                    probability = probability.cpu().numpy()
                    mask = mask.cpu().numpy()

                st.success("Prediction completed.")

                flood_percentage = mask.mean() * 100

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Predicted Flood Pixels",
                        f"{flood_percentage:.2f}%"
                    )

                with col2:
                    st.metric("Threshold", "0.50")

                fig, axes = plt.subplots(1, 2, figsize=(12, 5))

                axes[0].imshow(
                    probability, cmap="Blues", vmin=0, vmax=1
                )
                axes[0].set_title("Flood Probability Map")
                axes[0].axis("off")

                axes[1].imshow(mask, cmap="gray")
                axes[1].set_title("Predicted Flood Segmentation")
                axes[1].axis("off")

                st.pyplot(fig)
                plt.close(fig)

                st.caption(
                    "Flood-pixel percentage is the percentage of "
                    "the 256 × 256 prediction pixels classified as flood. "
                    "It is not crop-loss percentage."
                )

            except Exception as e:
                st.error(f"Prediction failed: {e}")
