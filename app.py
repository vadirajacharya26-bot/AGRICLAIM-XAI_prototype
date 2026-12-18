
try:
    # Convert GPS coordinates safely
    try:
        latitude_db = float(latitude.strip()) if latitude.strip() else None
    except ValueError:
        latitude_db = None

    try:
        longitude_db = float(longitude.strip()) if longitude.strip() else None
    except ValueError:
        longitude_db = None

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

    # Save claim permanently in Supabase
    get_supabase_client().table("claims").insert(
        database_record
    ).execute()

    # Store claim in current Streamlit session
    st.session_state["claim_record"] = claim_record

    st.success("Claim saved successfully in Supabase!")

except Exception as e:
    st.error(f"Database saving failed: {e}")
