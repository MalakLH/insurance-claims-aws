"""
Scoring package for insurance claims fraud and severity assessment.

This package provides runtime inference for:
1. Visual severity scoring (heuristic-based, overlap-aware damage assessment)
2. Fraud probability scoring (multimodal XGBoost with SHAP explanations)
3. Unified scoring service (combining both modules with error handling)

Architecture:
- severity.py: Overlap-aware visual damage severity scoring using 2D grid
  rasterization of YOLO-detected bounding boxes, weighted by damage type
- fraud.py: Loads trained XGBoost pipeline, engineers features from
  NormalizedClaimFields + VisionResult, returns calibrated fraud probability
  with SHAP-based human-readable reason codes
- service.py: Orchestrates both scoring modules, handles partial failures,
  returns unified ScoringResult contract

Contracts:
All inputs and outputs conform to strict Pydantic contracts defined in
src/contracts/:
- Input: NormalizedClaimFields (document extraction), VisionResult (YOLO)
- Output: ScoringResult containing SeverityResult and FraudResult

Usage:
    from src.scoring.service import score_claim
    from src.contracts.document import NormalizedClaimFields
    from src.contracts.vision import VisionResult

    result = score_claim(
        normalized_fields=NormalizedClaimFields(...),
        vision_result=VisionResult(...),
        claim_id="CLAIM-12345"
    )

    if result.status == ProcessingStatus.SUCCESS:
        print(f"Severity: {result.severity.level}")
        print(f"Fraud probability: {result.fraud.score:.2%}")
        print(f"Top risk factors: {result.fraud.risk_factors[:3]}")
"""

from src.scoring.fraud import score_fraud
from src.scoring.service import score_claim
from src.scoring.severity import score_visual_severity

__all__ = ["score_claim", "score_fraud", "score_visual_severity"]
