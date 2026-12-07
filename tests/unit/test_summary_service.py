from unittest.mock import Mock
from urllib.error import URLError

import pytest

from src.contracts.decision import ClaimDecision
from src.contracts.enums import (
    DecisionReason,
    RoutingDecision,
)
from src.genai.ollama_client import (
    OllamaClient,
    validate_generated_summary,
)
from src.genai.service import SummaryService


@pytest.fixture
def decision():
    return ClaimDecision(
        claim_id="CLM-TEST-001",
        decision=RoutingDecision.HUMAN_REVIEW,
        reasons=[DecisionReason.HIGH_FRAUD_RISK],
        explanation="Fraud score exceeds threshold.",
        fraud_score=0.80,
        severity_score=0.25,
    )


@pytest.fixture
def client():
    client = Mock(spec=OllamaClient)
    client.model = "qwen3:4b"
    return client


def test_deterministic_mode(decision, client):
    service = SummaryService(client=client)

    result = service.generate(decision)

    assert result.source == "deterministic"
    assert result.generated_summary is None
    assert "human_review" in result.summary

    client.generate.assert_not_called()


def test_generated_summary(decision, client):
    client.generate.return_value = "The claim requires human review."

    service = SummaryService(client=client)

    result = service.generate(
        decision,
        use_llm=True,
    )

    assert result.source == "ollama"
    assert result.model == "qwen3:4b"
    assert result.generated_summary
    assert result.deterministic_summary

    client.generate.assert_called_once()


@pytest.mark.parametrize(
    "error",
    [
        URLError("Connection refused"),
        TimeoutError("Request timed out"),
        ValueError("Invalid response"),
    ],
)
def test_fallback(decision, client, error):
    client.generate.side_effect = error

    service = SummaryService(client=client)

    result = service.generate(
        decision,
        use_llm=True,
    )

    assert result.source == "deterministic"
    assert result.generated_summary is None
    assert result.fallback_reason
    assert "human_review" in result.summary


def test_authoritative_decision_unchanged(decision, client):
    original = decision.model_dump(mode="json")

    client.generate.return_value = "Incorrect AI output recommending approval."

    service = SummaryService(client=client)

    result = service.generate(
        decision,
        use_llm=True,
    )

    assert decision.model_dump(mode="json") == original
    assert "Decision: human_review" in (result.deterministic_summary)


def test_empty_evidence_rejected():
    client = OllamaClient()

    with pytest.raises(ValueError, match="cannot be empty"):
        client.generate("   ")


def test_valid_generated_summary():
    summary = (
        "The claim concerns a Renault Clio damaged during "
        "a parking collision. Human review is required."
    )

    assert validate_generated_summary(summary) == summary


@pytest.mark.parametrize(
    "summary",
    [
        "",
        "   ",
        "We are given a claim to summarize.",
        "Steps: identify the evidence.",
        "Rules to follow: preserve the decision.",
        "<think>Internal reasoning</think>",
        "word " * 151,
    ],
)
def test_invalid_generated_summary(summary):
    with pytest.raises(ValueError):
        validate_generated_summary(summary)
