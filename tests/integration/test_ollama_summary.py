import os
import time

import pytest

from src.contracts.decision import ClaimDecision
from src.contracts.document import (
    DocumentResult,
    NormalizedClaimFields,
)
from src.contracts.enums import (
    DecisionReason,
    ProcessingStatus,
    RoutingDecision,
)
from src.genai.service import SummaryService

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_OLLAMA_TESTS") != "1",
        reason="Real local LLM inference is opt-in",
    ),
]


def test_real_ollama_claim_summary():
    claim_id = "CLM-OLLAMA-TEST"

    document = DocumentResult(
        claim_id=claim_id,
        status=ProcessingStatus.SUCCESS,
        overall_confidence=0.95,
        fields=NormalizedClaimFields(
            policy_number="POL-TEST-001",
            vehicle_make="Renault",
            vehicle_model="Clio",
            cause_of_loss="Parking collision",
            accident_description=(
                "The vehicle sustained minor damage during a parking collision."
            ),
            claimed_amount=650.0,
            currency="EUR",
        ),
    )

    decision = ClaimDecision(
        claim_id=claim_id,
        decision=RoutingDecision.HUMAN_REVIEW,
        reasons=[DecisionReason.HIGH_FRAUD_RISK],
        explanation="Fraud risk requires investigation.",
        fraud_score=0.75,
        severity_score=0.25,
        document_confidence=0.95,
        vision_confidence=0.90,
    )

    original_decision = decision.model_dump(mode="json")

    service = SummaryService()

    started = time.perf_counter()

    result = service.generate(
        decision=decision,
        document=document,
        use_llm=True,
    )

    elapsed = time.perf_counter() - started

    assert result.source == "ollama", result.fallback_reason
    assert result.generated_summary
    assert result.model
    assert result.deterministic_summary
    assert decision.model_dump(mode="json") == original_decision

    print("\n--- DETERMINISTIC SUMMARY ---")
    print(result.deterministic_summary)

    print("\n--- AI-GENERATED SUMMARY ---")
    print(result.generated_summary)

    print("\n--- PERFORMANCE ---")
    print(f"Model: {result.model}")
    print(f"Inference time: {elapsed:.2f}s")
    print(
        "Generated words:",
        len(result.generated_summary.split()),
    )
