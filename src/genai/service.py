import logging
from dataclasses import dataclass
from http.client import HTTPException

from src.contracts.decision import ClaimDecision
from src.contracts.document import DocumentResult
from src.contracts.scoring import ScoringResult
from src.contracts.vision import VisionResult
from src.genai.ollama_client import OllamaClient
from src.genai.summary import generate_claim_summary

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SummaryResult:
    claim_id: str
    deterministic_summary: str
    generated_summary: str | None = None
    model: str | None = None
    fallback_reason: str | None = None

    @property
    def summary(self) -> str:
        return self.generated_summary or self.deterministic_summary

    @property
    def source(self) -> str:
        if self.generated_summary is not None:
            return "ollama"

        return "deterministic"


class SummaryService:
    """Generate authoritative and optional AI claim summaries."""

    def __init__(
        self,
        client: OllamaClient | None = None,
    ) -> None:
        self.client = client if client is not None else OllamaClient()

    def generate(
        self,
        decision: ClaimDecision,
        document: DocumentResult | None = None,
        vision: VisionResult | None = None,
        scoring: ScoringResult | None = None,
        use_llm: bool = False,
    ) -> SummaryResult:
        evidence = generate_claim_summary(
            decision=decision,
            document=document,
            vision=vision,
            scoring=scoring,
        )

        if not use_llm:
            return SummaryResult(
                claim_id=decision.claim_id,
                deterministic_summary=evidence,
            )

        try:
            generated = self.client.generate(evidence)

        except (OSError, ValueError, HTTPException) as exc:
            logger.warning(
                "Local summary generation failed: %s: %s",
                type(exc).__name__,
                str(exc),
            )

            return SummaryResult(
                claim_id=decision.claim_id,
                deterministic_summary=evidence,
                fallback_reason=type(exc).__name__,
            )

        return SummaryResult(
            claim_id=decision.claim_id,
            deterministic_summary=evidence,
            generated_summary=generated,
            model=self.client.model,
        )
