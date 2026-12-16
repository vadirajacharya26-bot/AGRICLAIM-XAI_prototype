
import streamlit as st

st.set_page_config(
    page_title="AgriClaim-XAI",
    page_icon="🌾",
    layout="wide"
)

st.title("🌾 AgriClaim-XAI")

st.subheader(
    "Explainable Multimodal Crop Damage Assessment"
)

st.write(
    "Upload a crop image to begin damage assessment."
)

uploaded_file = st.file_uploader(
    "Upload Crop Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    st.image(
        uploaded_file,
        caption="Uploaded Crop Image",
        use_container_width=True
    )

    st.success("Image uploaded successfully!")
