import streamlit as st

from src.submission.client import ClaimsApiClient
from src.submission.schemas import (
    CreateUploadsRequest,
    CreateUploadsResponse,
    DocumentUploadRequest,
    ImageUploadRequest,
    SubmitClaimRequest,
)
from ui.uploads import upload_file


def render_submission(client: ClaimsApiClient) -> None:
    st.subheader("Submit a new claim")

    st.caption(
        "Upload your insurance claim document and photographs of the vehicle damage."
    )

    with st.form("claim_submission"):
        claimant_id = st.text_input(
            "Claimant ID",
            placeholder="CUSTOMER-001",
        )

        document = st.file_uploader(
            "Insurance claim document",
            type=["pdf", "jpg", "jpeg", "png", "tiff"],
            accept_multiple_files=False,
            help="Maximum size: 10 MiB",
        )

        images = st.file_uploader(
            "Vehicle damage photographs",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            help="1–10 photographs, maximum 5 MiB each",
        )

        submitted = st.form_submit_button(
            "Submit claim",
            type="primary",
            disabled="pending_submission" in st.session_state,
        )

    if submitted:
        if not claimant_id.strip():
            st.error("Please enter your claimant ID.")
            return

        if document is None or not images:
            st.error("Please provide a claim document and at least one photograph.")
            return

        try:
            with st.status(
                "Preparing claim submission...",
                expanded=True,
            ) as status:
                request = CreateUploadsRequest(
                    claimant_id=claimant_id.strip(),
                    document=DocumentUploadRequest(
                        content_type=document.type,
                        size_bytes=document.size,
                    ),
                    images=[
                        ImageUploadRequest(
                            content_type=image.type,
                            size_bytes=image.size,
                        )
                        for image in images
                    ],
                )

                st.write("Requesting secure upload URLs")

                instructions = CreateUploadsResponse.model_validate(
                    client.create_uploads(request)
                )

                st.write("Uploading claim document")

                document_reference = upload_file(
                    instructions.document,
                    document.getvalue(),
                )

                image_references = []

                for index, (image, upload) in enumerate(
                    zip(
                        images,
                        instructions.images,
                        strict=True,
                    ),
                    start=1,
                ):
                    st.write(f"Uploading photograph {index}/{len(images)}")

                    image_references.append(
                        upload_file(
                            upload,
                            image.getvalue(),
                        )
                    )

                submission = SubmitClaimRequest(
                    claimant_id=claimant_id.strip(),
                    document=document_reference,
                    images=image_references,
                )

                st.session_state["pending_submission"] = {
                    "claim_id": instructions.claim_id,
                    "request": submission.model_dump(mode="json"),
                }

                st.write("Finalizing claim submission")

                finalize_pending_submission(client)

                status.update(
                    label="Claim submitted successfully",
                    state="complete",
                    expanded=False,
                )

        except Exception as exc:
            st.error(
                f"Submission failed ({type(exc).__name__}). "
                "Check your files and AWS session."
            )

    if "pending_submission" in st.session_state:
        st.warning(
            "Your files have been uploaded, but submission "
            "has not been confirmed. You can retry finalization "
            "without uploading the files again."
        )

        if st.button("Retry finalization"):
            try:
                finalize_pending_submission(client)
                st.rerun()
            except Exception as exc:
                st.error(f"Finalization failed: {type(exc).__name__}")

    if "last_submitted_claim" in st.session_state:
        claim_id = st.session_state["last_submitted_claim"]

        st.success("Your claim has been accepted.")
        st.write("Save your claim ID:")
        st.code(claim_id, language=None)


def finalize_pending_submission(
    client: ClaimsApiClient,
) -> None:
    pending = st.session_state["pending_submission"]

    request = SubmitClaimRequest.model_validate(pending["request"])

    client.submit_claim(
        pending["claim_id"],
        request,
    )

    st.session_state["last_submitted_claim"] = pending["claim_id"]

    del st.session_state["pending_submission"]


def render_tracking(client: ClaimsApiClient) -> None:
    st.subheader("Track your claim")

    claim_id = st.text_input(
        "Claim ID",
        value=st.session_state.get(
            "last_submitted_claim",
            "",
        ),
        key="tracking_claim_id",
    )

    if not st.button("Check status", type="primary"):
        return

    if not claim_id.strip():
        st.warning("Enter a claim ID.")
        return

    try:
        with st.spinner("Retrieving claim status..."):
            claim = client.get_claim(claim_id.strip())

            results = client.get_results(claim_id.strip())

        status = claim["status"]

        col1, col2 = st.columns(2)

        col1.metric(
            "Claim status",
            status.replace("_", " ").title(),
        )

        col2.metric(
            "Processing workflow",
            results.get("workflow_status") or "Not started",
        )

        document = results.get("document")

        if document:
            st.success("Document analysis is available.")

            confidence = document.get("overall_confidence")

            if confidence is not None:
                st.metric(
                    "Document confidence",
                    f"{confidence:.1%}",
                )

        if status == "fast_tracked":
            st.success("Your claim has been selected for fast-track processing.")

        elif status == "pending_review":
            st.info("Your claim is awaiting human review.")

        elif status == "reviewed":
            outcome = claim.get(
                "review_outcome",
                "unavailable",
            )

            st.info(f"Review outcome: {outcome.replace('_', ' ').title()}")

        elif status == "failed":
            st.error("Claim processing encountered an error.")

        elif results.get("workflow_status") == "SUCCEEDED":
            st.info(
                "Document processing is complete. "
                "The final claim decision is not yet available."
            )

        else:
            st.info("Your claim is being processed. Check again shortly.")

    except Exception as exc:
        st.error(f"Unable to retrieve claim: {type(exc).__name__}")


def render(client: ClaimsApiClient) -> None:
    submit_tab, tracking_tab = st.tabs(["New claim", "Track claim"])

    with submit_tab:
        render_submission(client)

    with tracking_tab:
        render_tracking(client)
