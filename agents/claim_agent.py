
from datetime import date


def analyze_claim(claim):
    """
    Claim Understanding Agent:
    Checks submitted insurance claim information.
    """

    missing_information = []
    inconsistencies = []
    observations = []

    required_fields = {
        "farmer_name": "Farmer name",
        "contact_number": "Contact number",
        "state": "State",
        "district": "District",
        "village": "Village",
        "survey_number": "Survey number",
        "crop_name": "Crop name",
        "policy_number": "Insurance policy number",
        "description": "Damage description"
    }

    for field, label in required_fields.items():
        value = claim.get(field)
        if value is None or str(value).strip() == "":
            missing_information.append(label)

    latitude = claim.get("latitude", "")
    longitude = claim.get("longitude", "")

    if not latitude or not longitude:
        missing_information.append("GPS coordinates")
    else:
        try:
            lat = float(latitude)
            lon = float(longitude)

            if not (-90 <= lat <= 90):
                inconsistencies.append("Invalid latitude.")

            if not (-180 <= lon <= 180):
                inconsistencies.append("Invalid longitude.")

        except (ValueError, TypeError):
            inconsistencies.append(
                "GPS coordinates are not valid numbers."
            )

    try:
        sowing_date = date.fromisoformat(claim["sowing_date"])
        incident_date = date.fromisoformat(claim["incident_date"])

        if incident_date < sowing_date:
            inconsistencies.append(
                "Incident date is before sowing date."
            )

        if incident_date > date.today():
            inconsistencies.append(
                "Incident date is in the future."
            )

    except (KeyError, ValueError, TypeError):
        inconsistencies.append(
            "Sowing date or incident date is invalid."
        )

    try:
        area = float(claim.get("cultivated_area_acres", 0))

        if area <= 0:
            inconsistencies.append(
                "Cultivated area must be greater than zero."
            )

    except (ValueError, TypeError):
        inconsistencies.append("Cultivated area is invalid.")

    evidence = claim.get("uploaded_evidence", [])

    if not evidence:
        observations.append(
            "No crop damage photographs were uploaded."
        )
    else:
        observations.append(
            f"{len(evidence)} evidence photograph(s) uploaded."
        )

    if missing_information or inconsistencies:
        status = "Needs Human Review"
    else:
        status = "Information Check Passed"

    return {
        "agent": "Claim Understanding Agent",
        "claim_id": claim.get("claim_id", "Unknown"),
        "status": status,
        "missing_information": missing_information,
        "inconsistencies": inconsistencies,
        "observations": observations,
        "message": (
            "Claim information analysed successfully. "
            "This is a preliminary assessment, not claim approval."
        )
    }
