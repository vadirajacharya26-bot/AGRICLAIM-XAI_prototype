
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


@st.cache_resource
def get_supabase_client():
    from supabase import create_client

    return create_client(
        st.secrets["SUPABASE_URL"],
        st.secrets["SUPABASE_KEY"]
    )


PROJECT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT)

from src.model import UNet
from agents.claim_agent import analyze_claim

st.set_page_config(
    page_title="AgriClaim-XAI",
    page_icon="🌾",
    layout="wide"
)

st.title("🌾 AgriClaim-XAI")
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "Home",
        "Model Results",
        "Explainable AI",
        "Flood Prediction",
        "Insurance Claim Registration",
        "Fraud Detection",
        "Agentic AI Assessment",
        "Claim Explainability",
        "About"
    ]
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

        if (
            s1_pre.shape[0] != 2
            or s1_post.shape[0] != 2
            or s2_pre.shape[0] != 12
            or s2_post.shape[0] != 12
        ):
            raise ValueError(
                "Incorrect number of bands in uploaded files."
            )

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

        image = torch.from_numpy(
            image.copy()
        ).unsqueeze(0)

        image = F.interpolate(
            image,
            size=(256, 256),
            mode="bilinear",
            align_corners=False
        )

        return image.to(DEVICE)

    st.header("Flood Prediction")
    st.write(
        "Upload all four compatible satellite GeoTIFF files."
    )

    s1_pre_file = st.file_uploader(
        "Sentinel-1 Pre-event (2 bands)",
        type=["tif", "tiff"]
    )

    s1_post_file = st.file_uploader(
        "Sentinel-1 Post-event (2 bands)",
        type=["tif", "tiff"]
    )

    s2_pre_file = st.file_uploader(
        "Sentinel-2 Pre-event (12 bands)",
        type=["tif", "tiff"]
    )

    s2_post_file = st.file_uploader(
        "Sentinel-2 Post-event (12 bands)",
        type=["tif", "tiff"]
    )

    if st.button("Predict Flood Damage", type="primary"):

        if not all([
            s1_pre_file,
            s1_post_file,
            s2_pre_file,
            s2_post_file
        ]):
            st.error(
                "Please upload all four satellite images."
            )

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
                        s1_pre,
                        s1_post,
                        s2_pre,
                        s2_post
                    )

                    model = load_model()

                    with torch.no_grad():
                        logits = model(image)
                        probability = torch.sigmoid(
                            logits
                        )[0, 0]

                        mask = probability >= 0.5

                    probability = probability.cpu().numpy()
                    mask = mask.cpu().numpy()

                st.success("Prediction completed.")

                flood_percentage = mask.mean() * 100

                if "claim_record" in st.session_state:
                    claim = st.session_state["claim_record"]

                    claim["assessment"] = (
                        "Flood prediction completed"
                    )

                    claim["flood_assessment"] = {
                        "claim_id": claim["claim_id"],
                        "flood_pixel_percentage": round(
                            float(flood_percentage), 2
                        ),
                        "threshold": 0.50,
                        "model": "Fine-tuned U-Net",
                        "status": "Prediction completed"
                    }

                    st.session_state["claim_record"] = claim

                    st.success(
                        "Flood prediction linked to claim: "
                        + claim["claim_id"]
                    )

                else:
                    st.warning(
                        "No registered claim found. "
                        "Prediction is displayed but not linked to a claim."
                    )

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Predicted Flood Pixels",
                        f"{flood_percentage:.2f}%"
                    )

                with col2:
                    st.metric("Threshold", "0.50")

                fig, axes = plt.subplots(
                    1, 2, figsize=(12, 5)
                )

                axes[0].imshow(
                    probability,
                    cmap="Blues",
                    vmin=0,
                    vmax=1
                )

                axes[0].set_title("Flood Probability Map")
                axes[0].axis("off")

                axes[1].imshow(mask, cmap="gray")
                axes[1].set_title(
                    "Predicted Flood Segmentation"
                )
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



elif page == "Insurance Claim Registration":

    import uuid
    import hashlib

    st.header("Farmer Crop Insurance Claim Registration")

    st.write(
        "Register a crop damage claim for preliminary assessment. "
        "This prototype does not verify insurance policies or approve claims."
    )

    with st.form("insurance_claim_form"):

        st.subheader("Farmer Information")

        farmer_name = st.text_input("Farmer Name")
        contact = st.text_input("Contact Number")
        state = st.text_input("State")
        district = st.text_input("District")
        village = st.text_input("Village")
        survey_number = st.text_input("Survey Number")

        st.subheader("Farm GPS Location")

        latitude = st.text_input("Farm Latitude")
        longitude = st.text_input("Farm Longitude")

        st.subheader("Crop and Insurance Information")

        crop = st.text_input("Crop Name")

        area = st.number_input(
            "Cultivated Area (acres)",
            min_value=0.0,
            step=0.1
        )

        scheme = st.selectbox(
            "Insurance Scheme",
            ["PMFBY"]
        )

        policy_number = st.text_input(
            "Insurance Policy Number"
        )

        st.subheader("Incident Information")

        sowing_date = st.date_input("Sowing Date")
        incident_date = st.date_input("Incident Date")

        damage_type = st.selectbox(
            "Reported Damage Type",
            ["Flood", "Drought", "Pest", "Hailstorm", "Other"]
        )

        description = st.text_area(
            "Describe the crop damage"
        )

        st.subheader("Crop Damage Evidence")

        uploaded_photos = st.file_uploader(
            "Upload crop damage photographs",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True
        )

        submitted = st.form_submit_button(
            "Generate Claim Record",
            type="primary"
        )

    if submitted:

        if not farmer_name.strip() or not crop.strip():
            st.error(
                "Please enter the farmer name and crop name."
            )

        elif area <= 0:
            st.error(
                "Please enter a valid cultivated area."
            )

        elif incident_date < sowing_date:
            st.error(
                "Incident date cannot be before sowing date."
            )

        else:

            claim_id = (
                "AGX-" + uuid.uuid4().hex[:10].upper()
            )

            evidence_dir = os.path.join(
                PROJECT,
                "insurance_claims",
                "evidence",
                claim_id
            )

            os.makedirs(
                evidence_dir,
                exist_ok=True
            )

            evidence_records = []
            hashes = []

            for index, photo in enumerate(
                uploaded_photos or [],
                start=1
            ):

                file_bytes = photo.getvalue()

                file_hash = hashlib.sha256(
                    file_bytes
                ).hexdigest()

                extension = os.path.splitext(
                    photo.name
                )[1].lower()

                saved_name = (
                    f"evidence_{index}{extension}"
                )

                saved_path = os.path.join(
                    evidence_dir,
                    saved_name
                )

                with open(saved_path, "wb") as image_file:
                    image_file.write(file_bytes)

                evidence_records.append({
                    "filename": photo.name,
                    "saved_filename": saved_name,
                    "sha256": file_hash
                })

                hashes.append(file_hash)

            screening_flags = []

            if len(hashes) != len(set(hashes)):
                screening_flags.append(
                    "Identical image files were uploaded more than once."
                )

            # Create claim record
            claim_record = {
                "claim_id": claim_id,
                "farmer_name": farmer_name,
                "contact_number": contact,
                "state": state,
                "district": district,
                "village": village,
                "survey_number": survey_number,
                "latitude": latitude.strip(),
                "longitude": longitude.strip(),
                "crop_name": crop,
                "cultivated_area_acres": area,
                "insurance_scheme": scheme,
                "policy_number": policy_number,
                "sowing_date": sowing_date.isoformat(),
                "incident_date": incident_date.isoformat(),
                "damage_type": damage_type,
                "description": description,
                "uploaded_evidence": evidence_records,
                "fraud_screening_flags": screening_flags,
                "status": "Submitted - Pending Verification",
                "assessment": "Not yet performed"
            }

            # Save claim permanently in Supabase
            try:

                # Convert GPS coordinates safely
                try:
                    latitude_db = (
                        float(latitude.strip())
                        if latitude.strip()
                        else None
                    )
                except (ValueError, AttributeError):
                    latitude_db = None

                try:
                    longitude_db = (
                        float(longitude.strip())
                        if longitude.strip()
                        else None
                    )
                except (ValueError, AttributeError):
                    longitude_db = None

                # Prepare database record
                database_record = {
                    "claim_id": claim_record["claim_id"],
                    "farmer_name": farmer_name,
                    "contact_number": contact,
                    "state": state,
                    "district": district,
                    "village": village,
                    "survey_number": survey_number,
                    "latitude": latitude_db,
                    "longitude": longitude_db,
                    "crop": crop,
                    "cultivated_area": float(area),
                    "scheme": scheme,
                    "policy_number": policy_number,
                    "sowing_date": sowing_date.isoformat(),
                    "incident_date": incident_date.isoformat(),
                    "damage_type": damage_type,
                    "damage_description": description,
                    "evidence": evidence_records,
                    "fraud_screening_flags": screening_flags,
                    "claim_status": "Submitted - Pending Verification"
                }

                # Insert claim into Supabase
                get_supabase_client().table("claims").insert(
                    database_record
                ).execute()

                # Store claim in current Streamlit session
                st.session_state["claim_record"] = claim_record

                st.success(
                    "Claim saved successfully in Supabase!"
                )

                st.metric(
                    "Claim Reference",
                    claim_id
                )

                st.write(
                    "Uploaded photographs:",
                    len(evidence_records)
                )

            except Exception as e:
                st.error(
                    f"Database saving failed: {e}"
                )

    # Display current session claim
    if "claim_record" in st.session_state:

        record = st.session_state["claim_record"]

        st.success("Claim record available.")

        st.metric(
            "Claim Reference",
            record["claim_id"]
        )

        st.info(
            "Status: Submitted - Pending Verification"
        )

        st.write("**Uploaded evidence:**")

        if record.get("uploaded_evidence"):

            for item in record["uploaded_evidence"]:
                st.write("- " + item["filename"])

        else:
            st.write("No photographs uploaded.")

        st.download_button(
            "Download Claim Record (JSON)",
            data=json.dumps(record, indent=4),
            file_name=record["claim_id"] + ".json",
            mime="application/json"
        )

        st.warning(
            "This is a preliminary claim record. "
            "Policy validity, evidence authenticity, damage assessment "
            "and insurance eligibility have not yet been verified."
        )


elif page == "Fraud Detection":

    st.header("Fraud and Inconsistency Screening")

    record = st.session_state.get("claim_record")

    if not record:
        st.info(
            "Register a claim first to perform screening."
        )

    else:

        flags = []

        if not record.get("contact_number"):
            flags.append("Contact number is missing.")

        if not record.get("policy_number"):
            flags.append("Insurance policy number is missing.")

        if not record.get("survey_number"):
            flags.append("Farm survey number is missing.")

        lat = record.get("latitude", "").strip()
        lon = record.get("longitude", "").strip()

        if not lat or not lon:
            flags.append(
                "Farm GPS coordinates are missing."
            )

        else:
            try:
                lat_value = float(lat)
                lon_value = float(lon)

                if not (
                    -90 <= lat_value <= 90
                    and -180 <= lon_value <= 180
                ):
                    flags.append(
                        "Farm GPS coordinates are outside valid ranges."
                    )

            except ValueError:
                flags.append(
                    "Farm GPS coordinates are invalid."
                )

        if (
            not record.get("state")
            or not record.get("district")
            or not record.get("village")
        ):
            flags.append(
                "Farm location information is incomplete."
            )

        if not record.get("description"):
            flags.append(
                "Claim damage description is missing."
            )

        from datetime import date

        incident = date.fromisoformat(
            record["incident_date"]
        )

        if incident > date.today():
            flags.append(
                "Incident date is in the future."
            )

        # Check for identical uploaded images within this claim
        evidence = record.get(
            "uploaded_evidence",
            []
        )

        hashes = [
            item.get("sha256")
            for item in evidence
            if item.get("sha256")
        ]

        if len(hashes) != len(set(hashes)):
            flags.append(
                "Identical image files were uploaded more than once."
            )

        st.metric(
            "Claim Reference",
            record["claim_id"]
        )

        if flags:

            st.warning(
                "Review required: screening alerts found."
            )

            for flag in flags:
                st.write("⚠️", flag)

        else:
            st.success(
                "No basic screening alerts found."
            )

        st.warning(
            "These are preliminary rule-based alerts, not proof of fraud. "
            "No policy, GPS, weather, or external database verification "
            "has been performed."
        )



elif page == "Agentic AI Assessment":

    st.title("🤖 Agentic AI Claim Assessment")

    st.write(
        "Multiple AI agents analyse the submitted insurance claim "
        "and prepare a preliminary assessment."
    )

    claim = st.session_state.get("claim_record")

    if claim is None:
        st.warning("No claim found. Please register an insurance claim first.")

    else:
        if st.button("Run Agentic AI Assessment"):

            with st.spinner("AI agents are analysing the claim..."):

                result = analyze_claim(claim)

            st.subheader("Claim Understanding Agent")

            st.write("Claim ID:", result["claim_id"])
            st.write("Status:", result["status"])

            st.subheader("Missing Information")

            if result["missing_information"]:
                for item in result["missing_information"]:
                    st.warning(item)
            else:
                st.success("No missing required information found.")

            st.subheader("Inconsistencies")

            if result["inconsistencies"]:
                for item in result["inconsistencies"]:
                    st.error(item)
            else:
                st.success("No inconsistencies detected.")

            st.subheader("Observations")

            for item in result["observations"]:
                st.write("•", item)

            st.info(result["message"])

elif page == "Claim Explainability":

    st.header("Claim and Fraud Explainability")

    record = st.session_state.get("claim_record")

    if not record:

        st.info(
            "Register a claim first to view its explanation."
        )

    else:

        st.subheader("Claim Summary")

        st.write(
            "**Claim ID:**",
            record["claim_id"]
        )

        st.write(
            "**Farmer:**",
            record["farmer_name"]
        )

        st.write(
            "**Crop:**",
            record["crop_name"]
        )

        st.write(
            "**Damage type:**",
            record["damage_type"]
        )

        st.write(
            "**Incident date:**",
            record["incident_date"]
        )

        st.divider()

        st.subheader("Satellite Flood Assessment")

        flood_result = record.get("flood_assessment")

        if flood_result:

            st.success(
                "Flood prediction is linked to this claim."
            )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Flood Pixels",
                    str(
                        flood_result["flood_pixel_percentage"]
                    ) + "%"
                )

            with col2:
                st.metric(
                    "Prediction Threshold",
                    str(flood_result["threshold"])
                )

            st.write(
                "**Model:**",
                flood_result["model"]
            )

            st.write(
                "**Assessment status:**",
                flood_result["status"]
            )

            st.caption(
                "This percentage represents predicted flood pixels, "
                "not crop-loss percentage or insurance compensation."
            )

        else:

            st.info(
                "No satellite flood assessment is linked to this claim yet. "
                "Run Flood Prediction after registering the claim."
            )

        st.divider()

        st.subheader(
            "Why might this claim need review?"
        )

        explanations = {

            "Contact number is missing.": (
                "No contact number was provided.",
                "The farmer cannot be easily contacted.",
                "Request verified contact details."
            ),

            "Insurance policy number is missing.": (
                "The policy number was not provided.",
                "Insurance coverage cannot be checked.",
                "Request the policy document and verify it with the insurer."
            ),

            "Farm survey number is missing.": (
                "The farm survey number was not provided.",
                "The declared farm cannot be identified from this information.",
                "Request farm identification documents."
            ),

            "Farm location information is incomplete.": (
                "One or more location fields are missing.",
                "The farm location cannot be adequately identified.",
                "Obtain the complete state, district, and village details."
            ),

            "Claim damage description is missing.": (
                "No damage description was provided.",
                "The reported incident is not sufficiently described.",
                "Request a clear damage description."
            ),

            "Farm GPS coordinates are missing.": (
                "Latitude or longitude was not provided.",
                "The farm location cannot be checked using coordinates.",
                "Request the correct farm coordinates."
            ),

            "Farm GPS coordinates are invalid.": (
                "The submitted coordinates are not numeric.",
                "The farm location cannot be interpreted reliably.",
                "Request corrected latitude and longitude."
            ),

            "Farm GPS coordinates are outside valid ranges.": (
                "Latitude must be between -90 and 90 and longitude between -180 and 180.",
                "The submitted coordinates are geographically invalid.",
                "Request corrected coordinates."
            ),

            "Incident date is in the future.": (
                "The incident date is later than today's date.",
                "The incident timeline is inconsistent.",
                "Confirm the correct incident date."
            ),

            "Identical image files were uploaded more than once.": (
                "Two or more uploaded files have the same SHA-256 file hash.",
                "Repeated evidence may indicate accidental duplicate uploads or require further review.",
                "Ask the farmer or reviewer to confirm whether the repeated files are intentional."
            )
        }

        flags = []

        if not record.get("contact_number"):
            flags.append("Contact number is missing.")

        if not record.get("policy_number"):
            flags.append("Insurance policy number is missing.")

        if not record.get("survey_number"):
            flags.append("Farm survey number is missing.")

        if (
            not record.get("state")
            or not record.get("district")
            or not record.get("village")
        ):
            flags.append(
                "Farm location information is incomplete."
            )

        if not record.get("description"):
            flags.append(
                "Claim damage description is missing."
            )

        lat = record.get("latitude", "").strip()
        lon = record.get("longitude", "").strip()

        if not lat or not lon:

            flags.append(
                "Farm GPS coordinates are missing."
            )

        else:

            try:
                lat_value = float(lat)
                lon_value = float(lon)

                if not (
                    -90 <= lat_value <= 90
                    and -180 <= lon_value <= 180
                ):
                    flags.append(
                        "Farm GPS coordinates are outside valid ranges."
                    )

            except ValueError:
                flags.append(
                    "Farm GPS coordinates are invalid."
                )

        from datetime import date

        if date.fromisoformat(
            record["incident_date"]
        ) > date.today():

            flags.append(
                "Incident date is in the future."
            )

        evidence = record.get(
            "uploaded_evidence",
            []
        )

        hashes = [
            item.get("sha256")
            for item in evidence
            if item.get("sha256")
        ]

        if len(hashes) != len(set(hashes)):
            flags.append(
                "Identical image files were uploaded more than once."
            )

        if (
            "Identical image files were uploaded more than once."
            in flags
        ):

            st.subheader("Duplicate Image Evidence")

            hash_groups = {}

            for item in evidence:

                file_hash = item.get("sha256")

                if file_hash:
                    hash_groups.setdefault(
                        file_hash,
                        []
                    ).append(
                        item.get(
                            "original_filename",
                            "Unknown file"
                        )
                    )

            for file_hash, filenames in hash_groups.items():

                if len(filenames) > 1:

                    st.write(
                        "**Matching files:**",
                        ", ".join(filenames)
                    )

                    st.caption(
                        "SHA-256: " + file_hash
                    )

        if flags:

            for flag in flags:

                reason, impact, action = explanations[flag]

                with st.expander(
                    flag,
                    expanded=True
                ):

                    st.write(
                        "**Why flagged:**",
                        reason
                    )

                    st.write(
                        "**Evidence:**",
                        flag
                    )

                    st.write(
                        "**Possible impact:**",
                        impact
                    )

                    st.write(
                        "**Recommended action:**",
                        action
                    )

        else:

            st.success(
                "No basic screening alerts found."
            )

            st.write(
                "This does not prove the claim is genuine. "
                "Further policy and evidence verification is still required."
            )


        st.divider()

        st.info(
            "AI flood segmentation and Grad-CAM/Occlusion explanations "
            "are not yet connected to this individual claim. "
            "Claim-specific damage explanations require running the "
            "model on that claim's satellite data."
        )

        # Generate downloadable claim assessment PDF
        import io
        from xml.sax.saxutils import escape
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import (
            SimpleDocTemplate,
            Paragraph,
            Spacer,
            HRFlowable
        )

        def pdf_text(value):
            return escape(
                str(
                    value
                    if value not in (None, "")
                    else "Not provided"
                )
            )

        pdf_buffer = io.BytesIO()

        document = SimpleDocTemplate(
            pdf_buffer,
            pagesize=A4,
            rightMargin=0.65 * inch,
            leftMargin=0.65 * inch,
            topMargin=0.65 * inch,
            bottomMargin=0.65 * inch
        )

        styles = getSampleStyleSheet()
        story = []

        story.append(
            Paragraph(
                "AgriClaim-XAI",
                styles["Title"]
            )
        )

        story.append(
            Paragraph(
                "Crop Insurance Claim Assessment Support Report",
                styles["Heading2"]
            )
        )

        story.append(Spacer(1, 12))

        story.append(
            Paragraph(
                "1. Claim Information",
                styles["Heading2"]
            )
        )

        details = [
            ("Claim ID", record.get("claim_id")),
            ("Farmer Name", record.get("farmer_name")),
            ("Contact Number", record.get("contact_number")),
            ("State", record.get("state")),
            ("District", record.get("district")),
            ("Village", record.get("village")),
            ("Survey Number", record.get("survey_number")),
            ("Latitude", record.get("latitude")),
            ("Longitude", record.get("longitude")),
            ("Crop", record.get("crop_name")),
            (
                "Cultivated Area (acres)",
                record.get("cultivated_area_acres")
            ),
            ("Insurance Scheme", record.get("insurance_scheme")),
            ("Policy Number", record.get("policy_number")),
            ("Sowing Date", record.get("sowing_date")),
            ("Incident Date", record.get("incident_date")),
            ("Reported Damage", record.get("damage_type")),
            ("Description", record.get("description")),
            ("Claim Status", record.get("status"))
        ]

        for label, value in details:

            story.append(
                Paragraph(
                    "<b>"
                    + pdf_text(label)
                    + ":</b> "
                    + pdf_text(value),
                    styles["BodyText"]
                )
            )

            story.append(Spacer(1, 4))

        story.append(Spacer(1, 10))
        story.append(HRFlowable(width="100%"))

        story.append(
            Paragraph(
                "2. Uploaded Evidence",
                styles["Heading2"]
            )
        )

        if evidence:

            for item in evidence:

                filename = item.get(
                    "filename",
                    "Unknown file"
                )

                story.append(
                    Paragraph(
                        "File: " + pdf_text(filename),
                        styles["BodyText"]
                    )
                )

        else:

            story.append(
                Paragraph(
                    "No photographs uploaded.",
                    styles["BodyText"]
                )
            )

        story.append(Spacer(1, 10))
        story.append(HRFlowable(width="100%"))

        story.append(
            Paragraph(
                "3. Screening Results",
                styles["Heading2"]
            )
        )

        if flags:

            for flag in flags:

                story.append(
                    Paragraph(
                        "Alert: " + pdf_text(flag),
                        styles["BodyText"]
                    )
                )

                story.append(Spacer(1, 4))

        else:

            story.append(
                Paragraph(
                    "No basic rule-based screening alerts found.",
                    styles["BodyText"]
                )
            )

        story.append(Spacer(1, 10))
        story.append(HRFlowable(width="100%"))

        story.append(
            Paragraph(
                "4. Satellite Flood Assessment",
                styles["Heading2"]
            )
        )

        flood_result = record.get("flood_assessment")

        if flood_result:

            story.append(
                Paragraph(
                    "<b>Predicted flood pixels:</b> "
                    + pdf_text(
                        str(
                            flood_result.get(
                                "flood_pixel_percentage"
                            )
                        ) + "%"
                    ),
                    styles["BodyText"]
                )
            )

            story.append(
                Paragraph(
                    "<b>Threshold:</b> "
                    + pdf_text(
                        flood_result.get("threshold")
                    ),
                    styles["BodyText"]
                )
            )

            story.append(
                Paragraph(
                    "<b>Model:</b> "
                    + pdf_text(
                        flood_result.get("model")
                    ),
                    styles["BodyText"]
                )
            )

            story.append(
                Paragraph(
                    "<b>Status:</b> "
                    + pdf_text(
                        flood_result.get("status")
                    ),
                    styles["BodyText"]
                )
            )

            story.append(
                Paragraph(
                    "Note: Flood-pixel percentage is not crop-loss percentage.",
                    styles["BodyText"]
                )
            )

        else:

            story.append(
                Paragraph(
                    "Satellite flood assessment has not been performed for this claim.",
                    styles["BodyText"]
                )
            )

        story.append(Spacer(1, 12))
        story.append(HRFlowable(width="100%"))

        story.append(
            Paragraph(
                "5. Review Recommendation",
                styles["Heading2"]
            )
        )

        story.append(
            Paragraph(
                "This report is for preliminary assessment support only. "
                "A qualified human reviewer must verify the submitted information, "
                "evidence, policy validity and actual crop damage before any "
                "insurance decision.",
                styles["BodyText"]
            )
        )

        story.append(Spacer(1, 10))

        story.append(
            Paragraph(
                "<b>Important limitation:</b> This prototype does not approve "
                "or reject claims, verify insurance policies, or calculate "
                "financial compensation.",
                styles["BodyText"]
            )
        )

        document.build(story)
        pdf_buffer.seek(0)

        st.download_button(
            label="Download Claim Assessment Report (PDF)",
            data=pdf_buffer.getvalue(),
            file_name=(
                record["claim_id"]
                + "_Assessment_Report.pdf"
            ),
            mime="application/pdf",
            type="primary"
        )
