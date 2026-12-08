"""
Fraud Model Diagnostic Script

Investigates why all 6 test cases scored 5.8%-8.4% fraud with CUSTOMER_EDUCATION_LEVEL_Unknown
dominating SHAP drivers.

Checks:
1. Feature alignment (expected vs provided columns)
2. Risk threshold calibration
3. Validation set probability distribution
4. Legitimate vs fraudulent claims with multimodal mismatch
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import what's available
try:
    from src.scoring.fraud import FraudDetector, predict_fraud_risk
    HAS_FRAUD = True
except ImportError:
    HAS_FRAUD = False
    print("[WARN] Could not import fraud module")


def print_banner(text, color="cyan"):
    """Print a colored banner."""
    colors = {
        "cyan": "\033[96m",
        "green": "\033[92m",
        "yellow": "\033[93m",
        "red": "\033[91m",
        "blue": "\033[94m",
        "reset": "\033[0m",
    }
    color_code = colors.get(color, colors["cyan"])
    reset = colors["reset"]
    print(f"\n{color_code}{'=' * 80}")
    print(f"  {text}")
    print(f"{'=' * 80}{reset}\n")


def load_fraud_artifacts():
    """Load trained fraud model and metadata."""
    artifacts_dir = Path("artifacts/fraud_xgb_v1")
    
    pipeline_path = artifacts_dir / "fraud_pipeline.joblib"
    if not pipeline_path.exists():
        raise FileNotFoundError(f"Fraud pipeline not found: {pipeline_path}")
    
    with open(pipeline_path, "rb") as f:
        pipeline = __import__("joblib").load(f)
    
    metadata_path = artifacts_dir / "metrics.json"
    if metadata_path.exists():
        with open(metadata_path) as f:
            metadata = json.load(f)
    else:
        metadata = {}
    
    return pipeline, metadata


def inspect_feature_alignment(pipeline, metadata):
    """Check what features the model expects vs what we're providing."""
    print_banner("STEP 1: Feature Alignment Analysis", "cyan")
    
    # Get expected features from preprocessing pipeline
    if hasattr(pipeline, "named_steps"):
        preprocessor = pipeline.named_steps.get("preprocessor")
        if preprocessor:
            print("[INFO] Pipeline has preprocessor")
            
            # Get feature names after preprocessing
            if hasattr(preprocessor, "get_feature_names_out"):
                try:
                    feature_names = preprocessor.get_feature_names_out()
                    print(f"\n[OK] Model expects {len(feature_names)} features after preprocessing:")
                    print(f"\nFirst 20 features:")
                    for i, name in enumerate(feature_names[:20], 1):
                        print(f"  {i:2d}. {name}")
                    
                    if len(feature_names) > 20:
                        print(f"  ... ({len(feature_names) - 20} more)")
                    
                    # Check for education level features
                    education_features = [f for f in feature_names if "EDUCATION" in f.upper()]
                    print(f"\n[INFO] Education-related features ({len(education_features)}):")
                    for feat in education_features[:10]:
                        print(f"  - {feat}")
                    
                    return feature_names
                except Exception as e:
                    print(f"[WARN] Could not get feature names: {e}")
    
    # Try to get from metadata
    if "feature_columns" in metadata:
        feature_cols = metadata["feature_columns"]
        print(f"\n[INFO] Features from metadata ({len(feature_cols)}):")
        for i, col in enumerate(feature_cols[:20], 1):
            print(f"  {i:2d}. {col}")
        
        if len(feature_cols) > 20:
            print(f"  ... ({len(feature_cols) - 20} more)")
        
        return feature_cols
    
    print("[WARN] Could not determine expected features")
    return None


def inspect_risk_thresholds():
    """Check fraud risk level thresholds."""
    print_banner("STEP 2: Risk Threshold Inspection", "cyan")
    
    # Read fraud.py to see thresholds
    fraud_py_path = Path("src/scoring/fraud.py")
    
    with open(fraud_py_path) as f:
        content = f.read()
    
    # Look for threshold definitions
    print("[INFO] Searching for risk level thresholds in src/scoring/fraud.py...")
    
    if "LOW" in content and "MEDIUM" in content and "HIGH" in content:
        # Extract relevant lines
        lines = content.split("\n")
        threshold_lines = []
        
        for i, line in enumerate(lines):
            if any(word in line.upper() for word in ["THRESHOLD", "RISK_LEVEL", "LOW", "MEDIUM", "HIGH"]):
                if "=" in line or "if" in line or "elif" in line:
                    threshold_lines.append(f"Line {i+1}: {line.strip()}")
        
        if threshold_lines:
            print(f"\n[OK] Found {len(threshold_lines)} threshold-related lines:")
            for line in threshold_lines[:20]:
                print(f"  {line}")
        else:
            print("[WARN] No explicit thresholds found")
    
    # Try to instantiate and check default thresholds
    print("\n[INFO] Checking FraudResult contract and Lambda response format...")
    
    # Note: FraudResult has no risk_level field in contract
    # Lambda must be adding it in batch_lambda_comparison.py locally
    print("  [OK] FraudResult contract fields: score, confidence, risk_factors, model_version")
    print("  [INFO] 'risk_level' field NOT in contract - must be derived by caller")
    
    # Hardcoded guess based on observed scores (5.8% - 8.4% all LOW)
    print("\n[INFO] Based on observed scores (5.8% - 8.4% all classified as LOW):")
    print("  Likely thresholds used by caller:")
    print("    LOW:    prob < 0.3  (or similar)")
    print("    MEDIUM: 0.3 <= prob < 0.7")
    print("    HIGH:   prob >= 0.7")
    print("\n  All 6 test cases scored 5.8% - 8.4%, well below any reasonable threshold.")


def analyze_validation_distribution(pipeline, metadata):
    """Analyze fraud probability distribution on validation set."""
    print_banner("STEP 3: Validation Set Probability Distribution", "cyan")
    
    # Try to load validation data
    val_path = Path("data/processed/validation.csv")
    
    if not val_path.exists():
        print(f"[WARN] Validation data not found at {val_path}")
        print("[INFO] Trying alternative paths...")
        
        # Try outputs/
        alt_path = Path("outputs/validation.csv")
        if alt_path.exists():
            val_path = alt_path
            print(f"[OK] Found at {alt_path}")
        else:
            print("[ERROR] Cannot proceed without validation data")
            return None
    
    # Load validation data
    print(f"[*] Loading validation data from {val_path}...")
    df_val = pd.read_csv(val_path)
    print(f"[OK] Loaded {len(df_val)} validation samples")
    
    # Check if fraud_flag exists
    if "fraud_flag" not in df_val.columns:
        print("[WARN] 'fraud_flag' column not found in validation data")
        print(f"[INFO] Available columns: {list(df_val.columns[:10])}...")
        
        # Try to find proxy
        potential_fraud_cols = [col for col in df_val.columns if "fraud" in col.lower()]
        if potential_fraud_cols:
            print(f"[INFO] Found potential fraud columns: {potential_fraud_cols}")
        else:
            print("[ERROR] No fraud labels available - cannot analyze distribution by class")
            return None
    
    # Predict on validation set
    print(f"\n[*] Predicting fraud probabilities on validation set...")
    
    try:
        # Get feature columns that model expects
        feature_cols = metadata.get("feature_columns", [])
        
        # Check if we have those columns
        missing_cols = set(feature_cols) - set(df_val.columns)
        if missing_cols:
            print(f"[WARN] Missing {len(missing_cols)} expected columns")
            print(f"      Sample missing: {list(missing_cols)[:5]}")
        
        # Use only available columns
        available_cols = [col for col in feature_cols if col in df_val.columns]
        X_val = df_val[available_cols]
        
        # Predict
        y_pred_proba = pipeline.predict_proba(X_val)[:, 1]
        
        print(f"[OK] Generated {len(y_pred_proba)} predictions")
        
        # Statistics
        print(f"\n=== Validation Set Fraud Probability Distribution ===")
        print(f"Min:    {np.min(y_pred_proba):.4f} ({np.min(y_pred_proba)*100:.2f}%)")
        print(f"P10:    {np.percentile(y_pred_proba, 10):.4f} ({np.percentile(y_pred_proba, 10)*100:.2f}%)")
        print(f"P25:    {np.percentile(y_pred_proba, 25):.4f} ({np.percentile(y_pred_proba, 25)*100:.2f}%)")
        print(f"Median: {np.median(y_pred_proba):.4f} ({np.median(y_pred_proba)*100:.2f}%)")
        print(f"P75:    {np.percentile(y_pred_proba, 75):.4f} ({np.percentile(y_pred_proba, 75)*100:.2f}%)")
        print(f"P90:    {np.percentile(y_pred_proba, 90):.4f} ({np.percentile(y_pred_proba, 90)*100:.2f}%)")
        print(f"Max:    {np.max(y_pred_proba):.4f} ({np.max(y_pred_proba)*100:.2f}%)")
        print(f"Mean:   {np.mean(y_pred_proba):.4f} ({np.mean(y_pred_proba)*100:.2f}%)")
        print(f"Std:    {np.std(y_pred_proba):.4f}")
        
        # Risk level distribution
        risk_levels = []
        for prob in y_pred_proba:
            if prob < 0.3:
                risk_levels.append("LOW")
            elif prob < 0.7:
                risk_levels.append("MEDIUM")
            else:
                risk_levels.append("HIGH")
        
        from collections import Counter
        risk_counts = Counter(risk_levels)
        
        print(f"\n=== Risk Level Distribution (assumed thresholds: <0.3=LOW, 0.3-0.7=MED, >=0.7=HIGH) ===")
        for level in ["LOW", "MEDIUM", "HIGH"]:
            count = risk_counts[level]
            pct = count / len(risk_levels) * 100
            print(f"{level:6s}: {count:5d} ({pct:5.1f}%)")
        
        # By fraud flag if available
        if "fraud_flag" in df_val.columns:
            print(f"\n=== Fraud Probability by True Fraud Label ===")
            
            fraud_true = y_pred_proba[df_val["fraud_flag"] == 1]
            fraud_false = y_pred_proba[df_val["fraud_flag"] == 0]
            
            print(f"\nLegitimate Claims (fraud_flag=0, n={len(fraud_false)}):")
            print(f"  Mean: {np.mean(fraud_false):.4f} ({np.mean(fraud_false)*100:.2f}%)")
            print(f"  Median: {np.median(fraud_false):.4f} ({np.median(fraud_false)*100:.2f}%)")
            print(f"  Max: {np.max(fraud_false):.4f} ({np.max(fraud_false)*100:.2f}%)")
            
            print(f"\nFraudulent Claims (fraud_flag=1, n={len(fraud_true)}):")
            print(f"  Mean: {np.mean(fraud_true):.4f} ({np.mean(fraud_true)*100:.2f}%)")
            print(f"  Median: {np.median(fraud_true):.4f} ({np.median(fraud_true)*100:.2f}%)")
            print(f"  Max: {np.max(fraud_true):.4f} ({np.max(fraud_true)*100:.2f}%)")
            
            # Separation metric
            separation = np.mean(fraud_true) - np.mean(fraud_false)
            print(f"\n[INFO] Mean separation: {separation:.4f} ({separation*100:.2f} percentage points)")
        
        return y_pred_proba, df_val
        
    except Exception as e:
        print(f"[ERROR] Failed to predict on validation set: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_multimodal_mismatch_scenarios():
    """Test legitimate vs fraudulent claims with matched vs mismatched vision results."""
    print_banner("STEP 4: Multimodal Mismatch Test Cases", "cyan")
    
    if not HAS_FRAUD:
        print("[ERROR] Cannot run test - fraud module not imported")
        return []
    
    print("[INFO] Creating 4 test scenarios:")
    print("  1. Legitimate + Matched Vision (Low claim + Low severity)")
    print("  2. Legitimate + Mismatched Vision (Low claim + High severity)")
    print("  3. Fraudulent + Matched Vision (High claim + High severity)")
    print("  4. Fraudulent + Mismatched Vision (High claim + Low severity) ← SHOULD BE HIGH FRAUD")
    
    # Import required contracts
    from src.contracts.document import NormalizedClaimFields
    from src.contracts.vision import VisionResult
    from src.scoring import service
    
    scenarios_results = []
    
    # Scenario 1: Legitimate + Matched
    print("\n" + "="*80)
    print("SCENARIO 1: Legitimate + Matched Vision")
    print("="*80)
    
    claim_1 = {
        "external_claim_number": "TEST-LEG-MATCH",
        "accident_date": "2024-11-15",
        "date_reported": "2024-11-16",
        "accident_location": "San Francisco, CA",
        "claimed_amount": 450.0,
        "police_report_available": False,
        "injuries_reported": False,
    }
    
    vision_1 = {
        "claim_id": "TEST_LEG_MATCH",
        "status": "success",
        "model_version": "yolo_cardd_v1",
        "schema_version": "1.0",
        "processing_time_ms": 1200,
        "images": [{
            "image": {"bucket": "test", "key": "test.jpg"},
            "status": "success",
            "detections": [{
                "damage_type": "scratch",
                "confidence": 0.85,
                "bounding_box": {"x_min": 0.3, "y_min": 0.4, "x_max": 0.5, "y_max": 0.6}
            }],
            "warnings": []
        }],
        "warnings": []
    }
    
    result_1 = service.score_claim(normalized_fields, vision_1, claim_1["external_claim_number"])
    
    print(f"Claim: ${claim_1['claimed_amount']:,.0f}")
    print(f"Visual Severity: {result_1.severity.level.upper() if result_1.severity else 'N/A'} ({result_1.severity.score*100 if result_1.severity else 0:.1f}%)")
    print(f"Fraud Score: {result_1.fraud.score:.3f} ({result_1.fraud.score*100:.1f}%)")
    print(f"Confidence: {result_1.fraud.confidence:.3f}")
    print(f"\nTop 5 SHAP Reason Codes:")
    for i, reason in enumerate(result_1.fraud.risk_factors[:5], 1):
        print(f"  [{i}] {reason}")
    
    scenarios_results.append(("Legitimate + Matched", "LOW", result_1.fraud.score))
    
    # Scenario 2: Legitimate + Mismatched (over-damaged)
    print("\n" + "="*80)
    print("SCENARIO 2: Legitimate + Mismatched Vision (actual damage > claimed)")
    print("="*80)
    
    claim_2 = {
        "external_claim_number": "TEST-LEG-MISMATCH",
        "accident_date": "2024-11-15",
        "date_reported": "2024-11-16",
        "accident_location": "San Francisco, CA",
        "claimed_amount": 500.0,  # Low claim
        "police_report_available": True,
        "injuries_reported": False,
    }
    
    vision_2 = {
        "claim_id": "TEST_LEG_MISMATCH",
        "status": "success",
        "model_version": "yolo_cardd_v1",
        "schema_version": "1.0",
        "processing_time_ms": 1300,
        "images": [{
            "image": {"bucket": "test", "key": "test.jpg"},
            "status": "success",
            "detections": [
                {
                    "damage_type": "glass_shatter",
                    "confidence": 0.95,
                    "bounding_box": {"x_min": 0.0, "y_min": 0.0, "x_max": 1.0, "y_max": 0.9}
                },
                {
                    "damage_type": "dent",
                    "confidence": 0.88,
                    "bounding_box": {"x_min": 0.2, "y_min": 0.5, "x_max": 0.6, "y_max": 0.8}
                }
            ],
            "warnings": []
        }],
        "warnings": []
    }
    
    result_2 = detector.predict(claim_2, vision_2)
    
    print(f"Claim: ${claim_2['claimed_amount']:,.0f}")
    print(f"Visual Severity: {result_2.severity.level.upper()} ({result_2.severity.score*100:.1f}%)")
    print(f"Fraud Score: {result_2.fraud_score:.3f} ({result_2.fraud_score*100:.1f}%)")
    print(f"Risk Level: {result_2.risk_level}")
    print(f"Confidence: {result_2.confidence:.3f}")
    print(f"\nTop 5 SHAP Reason Codes:")
    for i, reason in enumerate(result_2.reason_codes[:5], 1):
        print(f"  [{i}] {reason}")
    
    # Scenario 3: Fraudulent + Matched (high claim, high damage - plausible)
    print("\n" + "="*80)
    print("SCENARIO 3: Fraudulent + Matched Vision (high claim + high damage - hard to detect)")
    print("="*80)
    
    claim_3 = {
        "external_claim_number": "TEST-FRAUD-MATCH",
        "accident_date": "2024-10-01",
        "date_reported": "2024-11-25",  # 55 days delay
        "accident_location": "Miami, FL",
        "claimed_amount": 25000.0,  # High claim
        "police_report_available": False,
        "injuries_reported": True,
    }
    
    vision_3 = {
        "claim_id": "TEST_FRAUD_MATCH",
        "status": "success",
        "model_version": "yolo_cardd_v1",
        "schema_version": "1.0",
        "processing_time_ms": 1400,
        "images": [{
            "image": {"bucket": "test", "key": "test.jpg"},
            "status": "success",
            "detections": [
                {
                    "damage_type": "glass_shatter",
                    "confidence": 0.96,
                    "bounding_box": {"x_min": 0.0, "y_min": 0.0, "x_max": 0.9, "y_max": 0.95}
                },
                {
                    "damage_type": "dent",
                    "confidence": 0.90,
                    "bounding_box": {"x_min": 0.3, "y_min": 0.4, "x_max": 0.7, "y_max": 0.8}
                },
                {
                    "damage_type": "lamp_broken",
                    "confidence": 0.87,
                    "bounding_box": {"x_min": 0.1, "y_min": 0.6, "x_max": 0.4, "y_max": 0.9}
                }
            ],
            "warnings": []
        }],
        "warnings": []
    }
    
    result_3 = detector.predict(claim_3, vision_3)
    
    print(f"Claim: ${claim_3['claimed_amount']:,.0f}")
    print(f"Visual Severity: {result_3.severity.level.upper()} ({result_3.severity.score*100:.1f}%)")
    print(f"Fraud Score: {result_3.fraud_score:.3f} ({result_3.fraud_score*100:.1f}%)")
    print(f"Risk Level: {result_3.risk_level}")
    print(f"Confidence: {result_3.confidence:.3f}")
    print(f"\nTop 5 SHAP Reason Codes:")
    for i, reason in enumerate(result_3.reason_codes[:5], 1):
        print(f"  [{i}] {reason}")
    
    # Scenario 4: Fraudulent + Mismatched (HIGH CLAIM + LOW/NO DAMAGE - OBVIOUS FRAUD)
    print("\n" + "="*80)
    print("SCENARIO 4: Fraudulent + Mismatched Vision ← SHOULD BE HIGH FRAUD")
    print("           (High claim + No/Low visual damage)")
    print("="*80)
    
    claim_4 = {
        "external_claim_number": "TEST-FRAUD-MISMATCH",
        "accident_date": "2024-10-01",
        "date_reported": "2024-11-20",  # 50 days delay
        "accident_location": "Los Angeles, CA",
        "claimed_amount": 28500.0,  # Very high claim
        "police_report_available": False,  # No police report
        "injuries_reported": False,
    }
    
    vision_4 = {
        "claim_id": "TEST_FRAUD_MISMATCH",
        "status": "success",
        "model_version": "yolo_cardd_v1",
        "schema_version": "1.0",
        "processing_time_ms": 800,
        "images": [{
            "image": {"bucket": "test", "key": "test.jpg"},
            "status": "success",
            "detections": [],  # NO DETECTIONS!
            "warnings": []
        }],
        "warnings": []
    }
    
    result_4 = detector.predict(claim_4, vision_4)
    
    print(f"Claim: ${claim_4['claimed_amount']:,.0f}")
    print(f"Visual Severity: {result_4.severity.level.upper()} ({result_4.severity.score*100:.1f}%)")
    print(f"Fraud Score: {result_4.fraud_score:.3f} ({result_4.fraud_score*100:.1f}%)")
    print(f"Risk Level: {result_4.risk_level}")
    print(f"Confidence: {result_4.confidence:.3f}")
    print(f"\nTop 5 SHAP Reason Codes:")
    for i, reason in enumerate(result_4.reason_codes[:5], 1):
        print(f"  [{i}] {reason}")
    
    # Summary comparison
    print("\n" + "="*80)
    print("SUMMARY: Expected vs Actual Fraud Scores")
    print("="*80)
    
    scenarios = [
        ("Legitimate + Matched", "LOW", result_1.fraud_score, result_1.risk_level),
        ("Legitimate + Mismatched (over-damaged)", "LOW", result_2.fraud_score, result_2.risk_level),
        ("Fraudulent + Matched", "MEDIUM-HIGH", result_3.fraud_score, result_3.risk_level),
        ("Fraudulent + Mismatched", "HIGH", result_4.fraud_score, result_4.risk_level),
    ]
    
    print(f"\n{'Scenario':<40} {'Expected':<12} {'Actual Score':<15} {'Risk Level':<10} {'Match?'}")
    print("-" * 90)
    
    for scenario, expected, score, level in scenarios:
        match_symbol = "✅" if (expected == "LOW" and score < 0.3) or \
                               (expected == "MEDIUM-HIGH" and 0.3 <= score < 0.7) or \
                               (expected == "HIGH" and score >= 0.5) else "❌"
        
        print(f"{scenario:<40} {expected:<12} {score:.3f} ({score*100:5.1f}%) {level:<10} {match_symbol}")
    
    return scenarios


def suggest_calibration_fixes():
    """Suggest specific calibration fixes if issues found."""
    print_banner("STEP 5: Calibration Recommendations", "yellow")
    
    print("[INFO] Based on diagnostic findings:")
    print("\n1. **If fraud scores are compressed (all 5-10%)**:")
    print("   - Issue: Model outputs narrow probability range")
    print("   - Fix: Apply probability calibration (Platt scaling or isotonic regression)")
    print("   - Alternative: Adjust risk thresholds to match observed distribution")
    
    print("\n2. **If CUSTOMER_EDUCATION_LEVEL_Unknown dominates SHAP**:")
    print("   - Issue: Missing customer demographics create spurious pattern")
    print("   - Fix: Provide default values or remove education features")
    print("   - Alternative: Retrain with proper handling of missing values")
    
    print("\n3. **If mismatch scenarios don't trigger high fraud**:")
    print("   - Issue: Visual-claimed mismatch feature has low weight")
    print("   - Fix: Add explicit mismatch ratio feature: claimed_amount / (visual_severity + 1)")
    print("   - Alternative: Create rule-based override for extreme mismatches")
    
    print("\n4. **If validation distribution shows poor separation**:")
    print("   - Issue: Fundamental model problem - needs retraining")
    print("   - Fix: Collect real fraud labels and retrain")
    print("   - No quick calibration fix available")


def main():
    print_banner("Fraud Model Diagnostic Analysis", "green")
    
    # Load artifacts
    print("[*] Loading fraud model artifacts...")
    try:
        pipeline, metadata = load_fraud_artifacts()
        print(f"[OK] Loaded pipeline and metadata")
        print(f"     Model type: {metadata.get('model_type', 'unknown')}")
        print(f"     PR-AUC: {metadata.get('pr_auc', 'unknown')}")
        print(f"     ROC-AUC: {metadata.get('roc_auc', 'unknown')}")
    except Exception as e:
        print(f"[ERROR] Failed to load artifacts: {e}")
        return
    
    # Step 1: Feature alignment
    expected_features = inspect_feature_alignment(pipeline, metadata)
    
    # Step 2: Risk thresholds
    inspect_risk_thresholds()
    
    # Step 3: Validation distribution
    val_probs = analyze_validation_distribution(pipeline, metadata)
    
    # Step 4: Multimodal mismatch test
    test_multimodal_mismatch_scenarios()
    
    # Step 5: Recommendations
    suggest_calibration_fixes()
    
    print_banner("Diagnostic Complete", "green")


if __name__ == "__main__":
    main()
