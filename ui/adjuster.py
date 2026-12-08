import streamlit as st

from src.contracts.enums import ReviewOutcome
from src.contracts.feedback import ReviewFeedback
from src.submission.client import ClaimsApiClient, ClaimsApiError


def format_label(value: str) -> str:
    return value.replace("_", " ").title()


def render_document(document: dict | None) -> None:
    if not document:
        st.info("Document analysis is not available yet.")
        return

    col1, col2 = st.columns(2)

    col1.metric(
        "Extraction status",
        format_label(document["status"]),
    )

    confidence = document.get("overall_confidence")

    col2.metric(
        "Document confidence",
        f"{confidence:.1%}" if confidence is not None else "N/A",
    )

    fields = document.get("fields", {})
    confidences = document.get("field_confidences", {})

    rows = []

    for name, value in fields.items():
        field_confidence = confidences.get(name)

        rows.append(
            {
                "Field": format_label(name),
                "Extracted value": (str(value) if value is not None else "Missing"),
                "Confidence": (
                    f"{field_confidence:.1%}" if field_confidence is not None else "N/A"
                ),
            }
        )

    st.dataframe(
        rows,
        hide_index=True,
        use_container_width=True,
    )

    missing = document.get("missing_fields", [])

    if missing:
        st.warning(
            "Missing fields: " + ", ".join(format_label(field) for field in missing)
        )

    for warning in document.get("warnings", []):
        st.warning(warning)


def render_vision(vision: dict | None) -> None:
    if not vision:
        st.info("Vehicle damage analysis is not available yet.")
        return

    col1, col2 = st.columns(2)

    col1.metric("Model", vision.get("model_version", "N/A"))

    confidence = vision.get("overall_confidence")

    col2.metric(
        "Vision confidence",
        f"{confidence:.1%}" if confidence is not None else "N/A",
    )

    for index, image in enumerate(vision.get("images", []), start=1):
        with st.expander(f"Photograph {index}", expanded=True):
            st.write(
                "Status:",
                format_label(image["status"]),
            )

            detections = image.get("detections", [])

            if not detections:
                st.info("No damage detections available.")
                continue

            st.dataframe(
                [
                    {
                        "Damage type": format_label(detection["damage_type"]),
                        "Confidence": (f"{detection['confidence']:.1%}"),
                        "Bounding box": str(detection["bounding_box"]),
                    }
                    for detection in detections
                ],
                hide_index=True,
                use_container_width=True,
            )

    for warning in vision.get("warnings", []):
        st.warning(warning)


def render_scoring(scoring: dict | None) -> None:
    if not scoring:
        st.info("Risk assessment is not available yet.")
        return

    severity = scoring.get("severity")
    fraud = scoring.get("fraud")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Damage severity")

        if severity:
            st.metric("Severity score", f"{severity['score']:.2f}")
            st.progress(float(severity["score"]))
            st.write("Level:", format_label(severity["level"]))
            st.caption(f"Model: {severity['model_version']}")

            for explanation in severity.get("explanations", []):
                st.write(f"- {explanation}")
        else:
            st.info("Severity score unavailable.")

    with col2:
        st.subheader("Fraud risk")

        if fraud:
            st.metric("Fraud score", f"{fraud['score']:.2f}")
            st.progress(float(fraud["score"]))
            st.caption(f"Model: {fraud['model_version']}")

            for factor in fraud.get("risk_factors", []):
                st.write(f"- {factor}")

            contributions = fraud.get("feature_contributions", [])

            if contributions:
                st.dataframe(
                    contributions,
                    hide_index=True,
                    use_container_width=True,
                )
        else:
            st.info("Fraud score unavailable.")

    duplicate = scoring.get("duplicate_image_detected")

    if duplicate is True:
        st.warning("Duplicate photograph detected.")
    elif duplicate is False:
        st.success("No duplicate photograph detected.")
    else:
        st.info("Duplicate detection unavailable.")

    for warning in scoring.get("warnings", []):
        st.warning(warning)


def render_decision(decision: dict | None) -> None:
    if not decision:
        st.info("A routing decision has not been generated yet.")
        return

    if decision["decision"] == "fast_track":
        st.success("Fast-track processing")
    else:
        st.warning("Human review required")

    st.write(decision.get("explanation", ""))

    st.markdown("**Decision reasons**")

    for reason in decision.get("reasons", []):
        st.write(f"- {format_label(reason)}")

    st.caption(f"Routing policy: {decision.get('policy_version', 'N/A')}")

    with st.expander("Decision thresholds"):
        st.json(decision.get("thresholds", {}))


def render_review(
    client: ClaimsApiClient,
    claim: dict,
    feedback: dict | None,
) -> None:
    claim_id = claim["claim_id"]

    if feedback:
        st.success("Human review completed.")

        st.write(
            "Outcome:",
            format_label(feedback["outcome"]),
        )

        st.write("Reviewer:", feedback["reviewer_id"])
        st.write("Comments:", feedback.get("comments", ""))

        if feedback.get("approved_amount") is not None:
            st.write(
                "Approved amount:",
                feedback["approved_amount"],
            )

        with st.expander("Complete feedback record"):
            st.json(feedback)

        return

    if claim["status"] != "pending_review":
        st.info("Review is only available for claims that are awaiting human review.")
        return

    pending_key = f"pending_review_{claim_id}"

    with st.form(f"review_{claim_id}"):
        reviewer_id = st.text_input(
            "Reviewer ID",
            value="ADJUSTER-001",
        )

        outcome = st.selectbox(
            "Review outcome",
            options=[outcome.value for outcome in ReviewOutcome],
            format_func=format_label,
        )

        fraud_confirmation = st.selectbox(
            "Fraud confirmation",
            ["Not determined", "Confirmed fraud", "Not fraud"],
        )

        record_amount = st.checkbox("Record approved amount")

        approved_amount = st.number_input(
            "Approved amount",
            min_value=0.0,
            step=100.0,
        )

        record_severity = st.checkbox("Correct severity score")

        corrected_severity = st.slider(
            "Corrected severity",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01,
        )

        comments = st.text_area("Review comments")

        submitted = st.form_submit_button(
            "Submit review",
            type="primary",
            disabled=pending_key in st.session_state,
        )

    if submitted:
        if not reviewer_id.strip() or not comments.strip():
            st.error("Reviewer ID and comments are required.")
            return

        if record_amount and outcome != "approved":
            st.error("An approved amount requires an approved outcome.")
            return

        fraud_mapping = {
            "Not determined": None,
            "Confirmed fraud": True,
            "Not fraud": False,
        }

        try:
            review = ReviewFeedback(
                claim_id=claim_id,
                reviewer_id=reviewer_id.strip(),
                outcome=outcome,
                confirmed_fraud=fraud_mapping[fraud_confirmation],
                corrected_severity_score=(
                    corrected_severity if record_severity else None
                ),
                approved_amount=(approved_amount if record_amount else None),
                comments=comments.strip(),
            )

            st.session_state[pending_key] = review.model_dump(mode="json")

            client.submit_review(review)

            del st.session_state[pending_key]
            st.rerun()

        except Exception as exc:
            st.error(f"Review submission failed: {type(exc).__name__}")

    if pending_key in st.session_state:
        st.warning("Review submission has not been confirmed.")

        if st.button("Retry review submission", key=f"retry_{claim_id}"):
            try:
                review = ReviewFeedback.model_validate(st.session_state[pending_key])

                client.submit_review(review)

                del st.session_state[pending_key]
                st.rerun()

            except Exception as exc:
                st.error(f"Review retry failed: {type(exc).__name__}")


def render(client: ClaimsApiClient) -> None:
    st.subheader("Adjuster dashboard")

    st.caption(
        "Inspect incoming claims, assess automated analysis "
        "and submit human review feedback."
    )

    if st.button("Refresh claims"):
        st.rerun()

    try:
        response = client.list_claims(limit=100)
        claims = response["claims"]

    except ClaimsApiError as exc:
        st.error(f"Unable to retrieve claims: {exc.message}")
        return

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Loaded claims", len(claims))

    col2.metric(
        "Pending review",
        sum(claim["status"] == "pending_review" for claim in claims),
    )

    col3.metric(
        "Fast-tracked",
        sum(claim["status"] == "fast_tracked" for claim in claims),
    )

    col4.metric(
        "Reviewed",
        sum(claim["status"] == "reviewed" for claim in claims),
    )

    if response.get("next_cursor"):
        st.caption("Showing the first page of claims only.")

    status_filter = st.selectbox(
        "Filter by status",
        [
            "all",
            "submitted",
            "processing",
            "pending_review",
            "fast_tracked",
            "reviewed",
            "failed",
        ],
        format_func=format_label,
    )

    filtered = [
        claim
        for claim in claims
        if status_filter == "all" or claim["status"] == status_filter
    ]

    if not filtered:
        st.info("No claims match the selected filter.")
        return

    st.dataframe(
        [
            {
                "Claim ID": claim["claim_id"],
                "Claimant": claim.get("claimant_id", "N/A"),
                "Status": format_label(claim["status"]),
                "Submitted": claim.get("submitted_at", "N/A"),
            }
            for claim in filtered
        ],
        hide_index=True,
        use_container_width=True,
    )

    claim_id = st.selectbox(
        "Select a claim to inspect",
        options=[claim["claim_id"] for claim in filtered],
    )

    try:
        claim = client.get_claim(claim_id)
        results = client.get_results(claim_id)

    except ClaimsApiError as exc:
        st.error(f"Unable to retrieve claim: {exc.message}")
        return

    st.divider()

    st.subheader(claim_id)

    col1, col2 = st.columns(2)

    col1.metric("Claim status", format_label(claim["status"]))

    col2.metric(
        "Workflow status",
        results.get("workflow_status") or "Not started",
    )

    document, vision, scoring, decision, review = st.tabs(
        [
            "Document",
            "Damage analysis",
            "Risk assessment",
            "Routing decision",
            "Human review",
        ]
    )

    with document:
        render_document(results.get("document"))

    with vision:
        render_vision(results.get("vision"))

    with scoring:
        render_scoring(results.get("scoring"))

    with decision:
        render_decision(results.get("decision"))

    with review:
        render_review(client, claim, results.get("feedback"))
