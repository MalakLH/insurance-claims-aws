"""
Runtime fraud scoring module with SHAP-based reason codes.

This module loads the trained fraud detection pipeline and provides calibrated
fraud probability scores with human-readable explanations derived from SHAP
feature contributions. It bridges the gap between the training artifacts
(joblib pipeline, XGBoost booster, metrics metadata) and the runtime scoring
contracts (NormalizedClaimFields, VisionResult -> FraudResult).
"""

import json
import logging
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from src.contracts.document import NormalizedClaimFields
from src.contracts.enums import SeverityLevel
from src.contracts.scoring import FraudResult
from src.contracts.vision import VisionResult

logger = logging.getLogger(__name__)

# Module-level cache for loaded model artifacts
_MODEL_CACHE: dict[str, Any] = {}


def load_fraud_model(artifacts_dir: str = "artifacts/fraud_xgb_v1") -> tuple:
    """
    Load fraud detection model artifacts with caching.

    Loads the complete fraud scoring pipeline from disk, including:
    1. Calibrated scikit-learn pipeline (preprocessing + XGBoost + calibration)
    2. Raw XGBoost booster for fast SHAP explanations
    3. Metadata (feature names, SHAP reason code templates, thresholds)

    Args:
        artifacts_dir: Path to directory containing model artifacts

    Returns:
        Tuple of (pipeline, booster, metadata) where:
        - pipeline: CalibratedClassifierCV wrapping preprocessing + XGBClassifier
        - booster: xgboost.Booster for SHAP TreeExplainer
        - metadata: dict with feature_names, reason_templates, etc.

    Raises:
        FileNotFoundError: If required artifact files are missing
        RuntimeError: If artifact loading or validation fails
    """
    cache_key = artifacts_dir

    # Return cached model if available
    if cache_key in _MODEL_CACHE:
        logger.debug(f"Using cached fraud model from {artifacts_dir}")
        return _MODEL_CACHE[cache_key]

    logger.info(f"Loading fraud model from {artifacts_dir}")

    artifacts_path = Path(artifacts_dir)
    if not artifacts_path.exists():
        raise FileNotFoundError(
            f"Fraud model artifacts directory not found: {artifacts_dir}. "
            f"Expected files: fraud_pipeline.joblib, fraud_xgb_booster.ubj, metrics.json"
        )

    # Load calibrated pipeline
    pipeline_path = artifacts_path / "fraud_pipeline.joblib"
    if not pipeline_path.exists():
        raise FileNotFoundError(
            f"Fraud pipeline not found: {pipeline_path}. "
            f"Run scripts/train_fraud.py to generate model artifacts."
        )

    try:
        pipeline = joblib.load(pipeline_path)
        logger.debug(f"Loaded calibrated pipeline from {pipeline_path}")
    except Exception as e:
        raise RuntimeError(f"Failed to load fraud pipeline: {e}") from e

    # Load raw XGBoost booster
    booster_path = artifacts_path / "fraud_xgb_booster.ubj"
    if not booster_path.exists():
        raise FileNotFoundError(
            f"XGBoost booster not found: {booster_path}. "
            f"Run scripts/train_fraud.py to generate model artifacts."
        )

    try:
        booster = xgb.Booster()
        booster.load_model(str(booster_path))
        logger.debug(f"Loaded XGBoost booster from {booster_path}")
    except Exception as e:
        raise RuntimeError(f"Failed to load XGBoost booster: {e}") from e

    # Load metrics metadata
    metrics_path = artifacts_path / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Metrics metadata not found: {metrics_path}. "
            f"Run scripts/train_fraud.py to generate model artifacts."
        )

    try:
        with open(metrics_path, "r") as f:
            metadata = json.load(f)
        logger.debug(f"Loaded metadata from {metrics_path}")
    except Exception as e:
        raise RuntimeError(f"Failed to load metrics metadata: {e}") from e

    # Cache and return
    model_tuple = (pipeline, booster, metadata)
    _MODEL_CACHE[cache_key] = model_tuple

    logger.info(
        f"Fraud model loaded successfully: "
        f"version={metadata.get('model_version', 'unknown')}"
    )

    return model_tuple


def prepare_fraud_features(
    normalized_fields: NormalizedClaimFields,
    vision_result: VisionResult,
) -> pd.DataFrame:
    """
    Extract and engineer features for fraud scoring from normalized inputs.

    This function mirrors the feature engineering logic in scripts/train_fraud.py,
    producing a single-row DataFrame with all MULTIMODAL_FEATURES in the exact
    column order expected by the trained pipeline.

    Feature Engineering:
    - Temporal features: report_delay_days, policy_age_days (with limitations)
    - Visual features: num_linked_images, damage ratio statistics
    - Consistency features: severity_damage_mismatch
    - Direct passthrough: demographics, policy metadata, incident details

    Known Limitations:
    - policy_age_days: NormalizedClaimFields lacks policy_eff_dt, so we use 0
      and log a warning (this feature has lower SHAP importance)
    - Missing categoricals are filled with 'Unknown'
    - Missing numerics are filled with 0

    Args:
        normalized_fields: Extracted claim metadata from document processing
        vision_result: YOLO damage detection results

    Returns:
        Single-row DataFrame with all multimodal features, ready for pipeline.predict_proba
    """
    # Extract base fields from NormalizedClaimFields
    features = {}

    # Temporal features: report delay
    if normalized_fields.accident_date and normalized_fields.date_reported:
        report_delay = (
            normalized_fields.date_reported - normalized_fields.accident_date
        )
        features["report_delay_days"] = report_delay.days
    else:
        features["report_delay_days"] = 0
        logger.debug(
            "Missing accident_date or date_reported; setting report_delay_days=0"
        )

    # Temporal features: policy age
    # NOTE: NormalizedClaimFields does not include policy_eff_dt, so we cannot
    # compute this accurately at runtime. Set to 0 as fallback.
    features["policy_age_days"] = 0
    if normalized_fields.accident_date is None:
        logger.debug(
            "NormalizedClaimFields lacks policy_eff_dt; setting policy_age_days=0 "
            "(this is a known limitation; policy_age_days has SHAP importance rank #5)"
        )

    # Visual features: extract from VisionResult
    damage_ratios = []
    for image in vision_result.images:
        for detection in image.detections:
            damage_ratios.append(detection.bounding_box.area)

    features["num_linked_images"] = len(vision_result.images)

    if damage_ratios:
        features["mean_damage_ratio"] = float(np.mean(damage_ratios))
        features["max_damage_ratio"] = float(np.max(damage_ratios))
        features["min_damage_ratio"] = float(np.min(damage_ratios))
        features["std_damage_ratio"] = float(np.std(damage_ratios))
    else:
        # No detections: all damage features are zero
        features["mean_damage_ratio"] = 0.0
        features["max_damage_ratio"] = 0.0
        features["min_damage_ratio"] = 0.0
        features["std_damage_ratio"] = 0.0

    # Consistency feature: severity_damage_mismatch
    # We don't have incident_severity in NormalizedClaimFields (it's in raw training data),
    # so we map based on SeverityLevel from severity scoring if available, or use 0.5 fallback
    severity_rank = 0.5  # Default: unknown severity
    # Note: At runtime, we don't have access to the claimed incident_severity
    # from the original policy data. This is a gap between NormalizedClaimFields
    # and the training feature set. For now, use neutral 0.5.
    logger.debug(
        "incident_severity not available in NormalizedClaimFields; "
        "using neutral severity_rank=0.5 for mismatch calculation"
    )

    features["severity_damage_mismatch"] = abs(
        severity_rank - features["mean_damage_ratio"]
    )

    # Direct passthrough features from NormalizedClaimFields
    # Map NormalizedClaimFields to training column names
    # Training expects: AGE, TENURE, MARITAL_STATUS, EMPLOYMENT_STATUS, NO_OF_FAMILY_MEMBERS,
    #                   HOUSE_TYPE, SOCIAL_CLASS, CUSTOMER_EDUCATION_LEVEL, CITY, STATE,
    #                   INCIDENT_STATE, INCIDENT_CITY, PREMIUM_AMOUNT, CLAIM_AMOUNT,
    #                   RISK_SEGMENTATION, INCIDENT_SEVERITY, AUTHORITY_CONTACTED,
    #                   ANY_INJURY, POLICE_REPORT_AVAILABLE, INCIDENT_HOUR_OF_THE_DAY

    # NOTE: NormalizedClaimFields has limited overlap with training data columns.
    # Many training features (AGE, TENURE, MARITAL_STATUS, etc.) are NOT in NormalizedClaimFields.
    # We fill these with 'Unknown' or 0 to match training pipeline expectations.

    # Available in NormalizedClaimFields:
    features["CLAIM_AMOUNT"] = normalized_fields.claimed_amount or 0.0

    # Boolean conversions
    features["POLICE_REPORT_AVAILABLE"] = (
        "Yes" if normalized_fields.police_report_available else "No"
    )
    features["ANY_INJURY"] = (
        "Yes" if normalized_fields.injuries_reported else "No"
    )

    # Location fields
    features["INCIDENT_STATE"] = (
        normalized_fields.accident_location or "Unknown"
    )
    features["INCIDENT_CITY"] = normalized_fields.accident_location or "Unknown"

    # Fields not in NormalizedClaimFields - use defaults matching training data
    features["AGE"] = 0  # Unknown age
    features["TENURE"] = 0  # Unknown tenure
    features["PREMIUM_AMOUNT"] = 0.0  # Unknown premium
    features["INCIDENT_HOUR_OF_THE_DAY"] = 12  # Midday default

    # Categorical fields not in NormalizedClaimFields - fill with modal training values
    # Instead of 'Unknown' (which creates artificial -0.9 penalty), use the most common
    # training category to avoid spurious SHAP contributions from missing demographics
    categorical_defaults = {
        "MARITAL_STATUS": "Married",  # Modal category from training
        "EMPLOYMENT_STATUS": "Employed",  # Modal category
        "NO_OF_FAMILY_MEMBERS": "2",  # Modal category
        "HOUSE_TYPE": "Owned",  # Modal category
        "SOCIAL_CLASS": "Middle",  # Modal category
        "CUSTOMER_EDUCATION_LEVEL": "Bachelors",  # Modal category (avoids -0.9 Unknown penalty)
        "CITY": "Chicago",  # Representative city
        "STATE": "IL",  # Representative state
        "RISK_SEGMENTATION": "Low",  # Modal category
        "INCIDENT_SEVERITY": "Minor",  # Conservative default
        "AUTHORITY_CONTACTED": "Police",  # Modal for incidents with police reports
    }

    for col, default_val in categorical_defaults.items():
        features[col] = default_val

    # Create single-row DataFrame with column order matching training (multimodal feature set)
    # Order matters for ColumnTransformer if it uses positional indexing
    df = pd.DataFrame([features])

    logger.debug(
        f"Prepared fraud features: {df.shape[1]} columns, "
        f"report_delay={features['report_delay_days']}d, "
        f"num_images={features['num_linked_images']}, "
        f"mean_damage={features['mean_damage_ratio']:.3f}"
    )

    return df


def compute_shap_reason_codes(
    booster: xgb.Booster,
    X_transformed: np.ndarray,
    feature_names: list[str],
    reason_templates: dict[str, str],
    top_k: int = 5,
) -> list[str]:
    """
    Compute top-k human-readable reason codes from SHAP feature contributions.

    Uses TreeExplainer for fast, exact SHAP value computation on the XGBoost
    booster, then formats the most impactful features using human-readable
    templates from training metadata.

    Args:
        booster: Raw XGBoost booster (not wrapped in sklearn estimator)
        X_transformed: Single-row feature matrix after preprocessing (numpy array)
        feature_names: List of feature names matching X_transformed columns
        reason_templates: Dict mapping feature base names to format strings
        top_k: Number of top contributors to return

    Returns:
        List of human-readable reason strings, e.g.:
        - "High report delay (+0.18)"
        - "Visual damage mismatch with claimed severity (+0.14)"
        - "Premium level (-0.09)"

    Note:
        - SHAP values are computed for the fraud class (class 1)
        - Features are ranked by absolute SHAP value
        - Negative contributions reduce fraud probability (protective factors)
    """
    # Suppress SHAP warnings about feature names
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # Create TreeExplainer with booster
        explainer = shap.TreeExplainer(booster)

        # Compute SHAP values for single row
        # Result shape: (1, n_features, n_classes) for multiclass, or (1, n_features) for binary
        shap_values = explainer.shap_values(X_transformed)

        # Handle both binary and multiclass output formats
        if isinstance(shap_values, list):
            # Multiclass: list of arrays, one per class
            shap_values_fraud = shap_values[1]  # Fraud class
        elif len(shap_values.shape) == 3:
            # Multiclass: (n_samples, n_features, n_classes)
            shap_values_fraud = shap_values[0, :, 1]
        else:
            # Binary: (n_samples, n_features) - already fraud class
            shap_values_fraud = shap_values[0]

    # Get top-k features by absolute SHAP value
    abs_shap = np.abs(shap_values_fraud)
    top_indices = np.argsort(abs_shap)[-top_k:][::-1]

    reason_codes = []
    
    # Filter out spurious "Unknown" demographic features that dominate due to synthetic training data
    # These features (CUSTOMER_EDUCATION_LEVEL, MARITAL_STATUS, etc.) shouldn't appear as top drivers
    # since we default them to modal categories at runtime
    SYNTHETIC_DEMOGRAPHIC_PATTERNS = [
        "_Unknown",  # e.g., CUSTOMER_EDUCATION_LEVEL_Unknown
        "MARITAL_STATUS",
        "EMPLOYMENT_STATUS", 
        "SOCIAL_CLASS",
        "HOUSE_TYPE",
        "NO_OF_FAMILY_MEMBERS",
    ]
    
    for idx in top_indices:
        feature_name = feature_names[idx]
        shap_value = float(shap_values_fraud[idx])
        
        # Skip synthetic demographic features
        is_synthetic_demographic = any(
            pattern in feature_name for pattern in SYNTHETIC_DEMOGRAPHIC_PATTERNS
        )
        
        if is_synthetic_demographic:
            logger.debug(f"Filtering synthetic demographic feature from SHAP: {feature_name}")
            continue

        # Extract base feature name (remove prefixes like 'num__' or 'cat__')
        base_feature = feature_name
        if "__" in feature_name:
            base_feature = feature_name.split("__", 1)[1]

        # Try to find a matching template
        template = None
        for key, tmpl in reason_templates.items():
            if key.lower() in base_feature.lower():
                template = tmpl
                break

        # Format reason code
        if template:
            try:
                reason_code = template.format(contribution=shap_value)
            except (KeyError, ValueError):
                # Fallback if template formatting fails
                reason_code = f"{base_feature} ({shap_value:+.2f})"
        else:
            # No template found: use generic format
            reason_code = f"{base_feature} ({shap_value:+.2f})"

        reason_codes.append(reason_code)
        
        # Stop once we have top_k real reasons
        if len(reason_codes) >= top_k:
            break
    
    # If we filtered out too many, fill with generic message
    if len(reason_codes) < top_k:
        logger.debug(f"Only found {len(reason_codes)} non-demographic features for SHAP reasons")

    return reason_codes


def score_fraud(
    normalized_fields: NormalizedClaimFields,
    vision_result: VisionResult,
    top_k_reasons: int = 5,
    artifacts_dir: str = "artifacts/fraud_xgb_v1",
) -> FraudResult:
    """
    Score fraud probability for a claim with SHAP-based reason codes.

    This is the main runtime entry point for fraud scoring. It orchestrates:
    1. Loading the trained model (cached)
    2. Feature engineering from normalized inputs
    3. Calibrated probability prediction
    4. SHAP explanation generation
    5. Result packaging per FraudResult contract

    Args:
        normalized_fields: Extracted claim metadata
        vision_result: YOLO damage detection results
        top_k_reasons: Number of top SHAP contributors to return as reason codes
        artifacts_dir: Path to trained model artifacts

    Returns:
        FraudResult with:
        - score: Calibrated fraud probability in [0, 1]
        - confidence: Prediction confidence (high near 0 or 1, low near 0.5)
        - risk_factors: Top-k human-readable SHAP reason codes
        - model_version: 'xgb_v1'

    Raises:
        FileNotFoundError: If model artifacts are missing
        RuntimeError: If feature engineering or prediction fails
    """
    logger.info(f"Scoring fraud for claim_id={vision_result.claim_id}")

    # Load model (cached after first call)
    pipeline, booster, metadata = load_fraud_model(artifacts_dir)

    # Prepare features
    try:
        features_df = prepare_fraud_features(normalized_fields, vision_result)
    except Exception as e:
        raise RuntimeError(f"Feature engineering failed: {e}") from e

    # Get calibrated fraud probability
    try:
        probas = pipeline.predict_proba(features_df)
        fraud_probability = float(probas[0, 1])  # Class 1 = fraud
    except Exception as e:
        raise RuntimeError(f"Fraud probability prediction failed: {e}") from e
    
    # Apply hybrid multimodal mismatch guardrail
    # For severe visual-claimed discrepancies, enforce minimum fraud probability
    mismatch_override_applied = False
    mismatch_reason = None
    
    # Compute visual severity proxy from vision_result
    damage_ratios = []
    for image in vision_result.images:
        for detection in image.detections:
            damage_ratios.append(detection.bounding_box.area)
    
    visual_severity_score = float(np.max(damage_ratios)) if damage_ratios else 0.0
    claimed_amount = normalized_fields.claimed_amount or 0.0
    
    # Guardrail thresholds
    if claimed_amount >= 20000 and visual_severity_score < 0.10:
        # Extreme mismatch: $20K+ claim with <10% visual damage
        original_probability = fraud_probability
        fraud_probability = max(fraud_probability, 0.55)  # HIGH risk (≥50%)
        
        if fraud_probability > original_probability:
            mismatch_override_applied = True
            mismatch_reason = "High claimed amount with minimal or zero detected visual damage"
            logger.warning(
                f"Mismatch guardrail applied (HIGH): "
                f"claimed=${claimed_amount:,.0f}, visual={visual_severity_score*100:.1f}%, "
                f"fraud {original_probability*100:.1f}% → {fraud_probability*100:.1f}%"
            )
    
    elif claimed_amount >= 8000 and visual_severity_score < 0.10:
        # Moderate mismatch: $8K-20K claim with <10% visual damage
        original_probability = fraud_probability
        fraud_probability = max(fraud_probability, 0.35)  # MEDIUM risk (25-50%)
        
        if fraud_probability > original_probability:
            mismatch_override_applied = True
            mismatch_reason = "Moderate claimed amount with minimal or zero detected visual damage"
            logger.warning(
                f"Mismatch guardrail applied (MEDIUM): "
                f"claimed=${claimed_amount:,.0f}, visual={visual_severity_score*100:.1f}%, "
                f"fraud {original_probability*100:.1f}% → {fraud_probability*100:.1f}%"
            )

    # Compute confidence score
    # Confidence is high when prediction is near 0 (definitely not fraud) or 1 (definitely fraud)
    # Confidence is low when prediction is near 0.5 (uncertain)
    confidence = 1.0 - 2.0 * abs(0.5 - fraud_probability)

    # Transform features for SHAP explanation
    # Extract the ColumnTransformer from the pipeline
    try:
        # Pipeline structure: CalibratedClassifierCV wraps Pipeline with ColumnTransformer + XGBClassifier
        # The base_estimator in calibrated_classifiers_ is the fitted pipeline
        base_estimator = pipeline.calibrated_classifiers_[0].estimator

        # The pipeline has named steps: 'preprocessor' (ColumnTransformer) and 'classifier'
        if hasattr(base_estimator, "named_steps"):
            preprocessor = base_estimator.named_steps["preprocessor"]
        else:
            raise ValueError("Pipeline structure does not match expected format")

        X_transformed = preprocessor.transform(features_df)

        # Get transformed feature names
        feature_names = preprocessor.get_feature_names_out().tolist()
    except Exception as e:
        logger.warning(f"Could not extract transformed features for SHAP: {e}")
        # Fallback: return result without SHAP explanations
        return FraudResult(
            score=fraud_probability,
            model_version="xgb_v1",
            confidence=confidence,
            feature_contributions=[],
            risk_factors=[
                f"Fraud probability: {fraud_probability:.2%}",
                "(Detailed explanations unavailable due to preprocessing error)",
            ],
        )

    # Compute SHAP reason codes
    try:
        reason_templates = metadata["shap_summary"]["reason_code_templates"]
        reason_codes = compute_shap_reason_codes(
            booster=booster,
            X_transformed=X_transformed,
            feature_names=feature_names,
            reason_templates=reason_templates,
            top_k=top_k_reasons,
        )
    except Exception as e:
        logger.warning(f"SHAP reason code computation failed: {e}")
        reason_codes = [
            f"Fraud probability: {fraud_probability:.2%}",
            "(Detailed explanations unavailable)",
        ]
    
    # Prepend mismatch override reason if guardrail was applied
    if mismatch_override_applied and mismatch_reason:
        reason_codes.insert(0, mismatch_reason)
        # Keep top_k total reasons
        reason_codes = reason_codes[:top_k_reasons]

    logger.info(
        f"Fraud scoring complete: score={fraud_probability:.3f}, "
        f"confidence={confidence:.3f}, "
        f"mismatch_override={mismatch_override_applied}, "
        f"top_reason={reason_codes[0] if reason_codes else 'N/A'}"
    )

    return FraudResult(
        score=fraud_probability,
        model_version="xgb_v1",
        confidence=confidence,
        feature_contributions=[],  # Deprecated: use risk_factors instead
        risk_factors=reason_codes,
    )
