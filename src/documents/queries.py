from typing import Final

CLAIM_QUERIES: Final[dict[str, str]] = {
    # Policy and claimant information
    "external_claim_number": ("What is the claim number?"),
    "policy_number": ("What is the policy number?"),
    "claimant_name": ("What is the name of the claimant?"),
    # Vehicle information
    "vehicle_make": ("What is the make of the insured vehicle?"),
    "vehicle_model": ("What is the model of the insured vehicle?"),
    "vehicle_year": ("What is the manufacturing year of the insured vehicle?"),
    "vehicle_color": ("What is the color of the insured vehicle?"),
    "registration_number": ("What is the vehicle registration number?"),
    # Accident information
    "accident_date": ("What is the date of loss?"),
    "date_reported": ("On what date was the claim reported?"),
    "accident_location": ("Where did the accident occur?"),
    "cause_of_loss": ("What is the cause of loss?"),
    "accident_description": ("What is the description of the loss?"),
    # Financial and supporting information
    "claimed_amount": ("What is the claimed amount?"),
    "currency": ("What is the currency of the claimed amount?"),
    "police_report_available": ("Is a police report available?"),
    "witness_available": ("Is a witness available?"),
    "injuries_reported": ("Were any injuries reported?"),
}

FEATURE_TYPES: Final[tuple[str, ...]] = (
    "FORMS",
    "QUERIES",
)

MAX_ASYNC_QUERIES_PER_PAGE: Final[int] = 30


def build_queries_config() -> dict:
    if len(CLAIM_QUERIES) > MAX_ASYNC_QUERIES_PER_PAGE:
        raise ValueError("Too many queries for asynchronous Textract analysis")

    return {
        "Queries": [
            {
                "Text": question,
                "Alias": field_name,
                "Pages": ["1"],
            }
            for field_name, question in CLAIM_QUERIES.items()
        ]
    }


def build_analysis_options() -> dict:
    return {
        "FeatureTypes": list(FEATURE_TYPES),
        "QueriesConfig": build_queries_config(),
    }
