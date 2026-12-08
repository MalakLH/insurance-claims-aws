"""
Simple Fraud Model Diagnostic

Checks:
1. What features does the model expect vs what we're providing
2. Validation set probability distribution
3. Test 4 specific scenarios with mismatch
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.contracts.document import NormalizedClaimFields
from src.contracts.vision import VisionResult
from src.scoring import service


def print_section(title):
    print(f"\n{'='*80}")
    print(f"  {title}")
    print(f"{'='*80}\n")


def check_validation_distribution():
    """Check fraud probability distribution on validation set."""
    print_section("Validation Set Probability Distribution")
    
    # Load pipeline
    pipeline_path = Path("artifacts/fraud_xgb_v1/fraud_pipeline.joblib")
    if not pipeline_path.exists():
        print(f"[ERROR] Pipeline not found: {pipeline_path}")
        return
    
    pipeline = joblib.load(pipeline_path)
    print(f"[OK] Loaded pipeline from {pipeline_path}")
    
    # Load metrics
    metrics_path = Path("artifacts/fraud_xgb_v1/metrics.json")
    with open(metrics_path) as f:
        metrics = json.load(f)
    
    print(f"\n[INFO] Training Metrics:")
    print(f"  PR-AUC: {metrics.get('pr_auc', 'N/A')}")
    print(f"  ROC-AUC: {metrics.get('roc_auc', 'N/A')}")
    print(f"  Feature count: {metrics.get('n_features', 'N/A')}")
    
    # Try to load validation data
    val_path = Path("data/processed/validation.csv")
    if not val_path.exists():
        print(f"\n[WARN] Validation data not found at {val_path}")
        # Try to find training data instead
        train_path = Path("data/processed/train.csv")
        if train_path.exists():
            print(f"[INFO] Using training data instead: {train_path}")
            val_path = train_path
        else:
            print("[ERROR] No data available for analysis")
            return
    
    # Load data
    df = pd.read_csv(val_path)
    print(f"\n[OK] Loaded {len(df)} samples")
    print(f"[INFO] Columns: {list(df.columns[:15])}{'...' if len(df.columns) > 15 else ''}")
    
    # Check for fraud_flag
    if "fraud_flag" in df.columns:
        fraud_rate = df["fraud_flag"].mean()
        print(f"\n[INFO] Fraud rate in data: {fraud_rate:.2%} ({df['fraud_flag'].sum()} / {len(df)})")
    else:
        print(f"\n[WARN] No 'fraud_flag' column - cannot analyze by true labels")
    
    # Get expected feature columns
    feature_cols = metrics.get("feature_columns", [])
    if not feature_cols:
        print("[WARN] No feature_columns in metrics")
        return
    
    print(f"\n[INFO] Model expects {len(feature_cols)} features")
    
    # Check which columns are available
    missing_cols = set(feature_cols) - set(df.columns)
    if missing_cols:
        print(f"[WARN] Missing {len(missing_cols)} expected columns")
        print(f"      Sample missing: {list(missing_cols)[:5]}")
    
    # Use only available columns
    available_cols = [col for col in feature_cols if col in df.columns]
    X = df[available_cols]
    
    # Predict
    try:
        y_pred_proba = pipeline.predict_proba(X)[:, 1]
        
        print(f"\n[OK] Generated {len(y_pred_proba)} predictions")
        print(f"\n=== Fraud Probability Distribution ===")
        print(f"Min:    {np.min(y_pred_proba):.4f} ({np.min(y_pred_proba)*100:.2f}%)")
        print(f"P10:    {np.percentile(y_pred_proba, 10):.4f} ({np.percentile(y_pred_proba, 10)*100:.2f}%)")
        print(f"P25:    {np.percentile(y_pred_proba, 25):.4f} ({np.percentile(y_pred_proba, 25)*100:.2f}%)")
        print(f"Median: {np.median(y_pred_proba):.4f} ({np.median(y_pred_proba)*100:.2f}%)")
        print(f"P75:    {np.percentile(y_pred_proba, 75):.4f} ({np.percentile(y_pred_proba, 75)*100:.2f}%)")
        print(f"P90:    {np.percentile(y_pred_proba, 90):.4f} ({np.percentile(y_pred_proba, 90)*100:.2f}%)")
        print(f"Max:    {np.max(y_pred_proba):.4f} ({np.max(y_pred_proba)*100:.2f}%)")
        print(f"Mean:   {np.mean(y_pred_proba):.4f} ({np.mean(y_pred_proba)*100:.2f}%)")
        print(f"Std:    {np.std(y_pred_proba):.4f}")
        
        # Check if probabilities are compressed
        prob_range = np.max(y_pred_proba) - np.min(y_pred_proba)
        print(f"\n[INFO] Probability range: {prob_range:.4f} ({prob_range*100:.2f} percentage points)")
        
        if prob_range < 0.2:
            print("  ⚠️  NARROW RANGE - Model has poor discrimination!")
        elif prob_range < 0.5:
            print("  ⚠️  MODERATE RANGE - Model may need calibration")
        else:
            print("  ✓ Good range")
        
        # By fraud flag if available
        if "fraud_flag" in df.columns:
            print(f"\n=== Separation by True Fraud Label ===")
            
            fraud_true = y_pred_proba[df["fraud_flag"] == 1]
            fraud_false = y_pred_proba[df["fraud_flag"] == 0]
            
            if len(fraud_true) > 0:
                print(f"\nFraudulent Claims (fraud_flag=1, n={len(fraud_true)}):")
                print(f"  Mean: {np.mean(fraud_true):.4f} ({np.mean(fraud_true)*100:.2f}%)")
                print(f"  Median: {np.median(fraud_true):.4f} ({np.median(fraud_true)*100:.2f}%)")
                print(f"  Max: {np.max(fraud_true):.4f} ({np.max(fraud_true)*100:.2f}%)")
            
            if len(fraud_false) > 0:
                print(f"\nLegitimate Claims (fraud_flag=0, n={len(fraud_false)}):")
                print(f"  Mean: {np.mean(fraud_false):.4f} ({np.mean(fraud_false)*100:.2f}%)")
                print(f"  Median: {np.median(fraud_false):.4f} ({np.median(fraud_false)*100:.2f}%)")
                print(f"  Max: {np.max(fraud_false):.4f} ({np.max(fraud_false)*100:.2f}%)")
            
            if len(fraud_true) > 0 and len(fraud_false) > 0:
                separation = np.mean(fraud_true) - np.mean(fraud_false)
                print(f"\n[INFO] Mean separation: {separation:.4f} ({separation*100:.2f} percentage points)")
                
                if abs(separation) < 0.05:
                    print("  ⚠️  POOR SEPARATION - Model cannot distinguish fraud from legitimate!")
                elif abs(separation) < 0.15:
                    print("  ⚠️  WEAK SEPARATION - Model has limited discrimination")
                else:
                    print("  ✓ Adequate separation")
        
    except Exception as e:
        print(f"[ERROR] Prediction failed: {e}")
        import traceback
        traceback.print_exc()


def test_mismatch_scenarios():
    """Test 4 specific scenarios with multimodal mismatch."""
    print_section("Multimodal Mismatch Test (4 Scenarios)")
    
    test_cases = [
        {
            "name": "1. Legitimate + Matched (Low claim, Low damage)",
            "claim": {
                "external_claim_number": "TEST-001",
                "accident_date": "2024-11-15",
                "date_reported": "2024-11-16",
                "accident_location": "San Francisco, CA",
                "claimed_amount": 500.0,
                "police_report_available": True,
                "injuries_reported": False,
            },
            "vision": {
                "claim_id": "TEST_001",
                "status": "success",
                "model_version": "yolo_v1",
                "schema_version": "1.0",
                "processing_time_ms": 1000,
                "images": [{
                    "image": {"bucket": "test", "key": "test.jpg"},
                    "status": "success",
                    "detections": [{
                        "damage_type": "scratch",
                        "confidence": 0.85,
                        "bounding_box": {"x_min": 0.3, "y_min": 0.4, "x_max": 0.45, "y_max": 0.55}
                    }],
                    "warnings": []
                }],
                "warnings": []
            },
            "expected": "LOW (legitimate, matched)"
        },
        {
            "name": "2. Suspicious - Moderate Claim, No Damage",
            "claim": {
                "external_claim_number": "TEST-002",
                "accident_date": "2024-10-10",
                "date_reported": "2024-11-20",  # 41 days delay
                "accident_location": "Los Angeles, CA",
                "claimed_amount": 8500.0,
                "police_report_available": False,
                "injuries_reported": False,
            },
            "vision": {
                "claim_id": "TEST_002",
                "status": "success",
                "model_version": "yolo_v1",
                "schema_version": "1.0",
                "processing_time_ms": 800,
                "images": [{
                    "image": {"bucket": "test", "key": "test.jpg"},
                    "status": "success",
                    "detections": [],  # NO DAMAGE
                    "warnings": []
                }],
                "warnings": []
            },
            "expected": "MEDIUM-HIGH (suspicious mismatch)"
        },
        {
            "name": "3. Very Suspicious - High Claim, No Damage",
            "claim": {
                "external_claim_number": "TEST-003",
                "accident_date": "2024-10-01",
                "date_reported": "2024-11-25",  # 55 days delay
                "accident_location": "Miami, FL",
                "claimed_amount": 28500.0,
                "police_report_available": False,
                "injuries_reported": True,
            },
            "vision": {
                "claim_id": "TEST_003",
                "status": "success",
                "model_version": "yolo_v1",
                "schema_version": "1.0",
                "processing_time_ms": 800,
                "images": [{
                    "image": {"bucket": "test", "key": "test.jpg"},
                    "status": "success",
                    "detections": [],  # NO DAMAGE despite $28.5K claim!
                    "warnings": []
                }],
                "warnings": []
            },
            "expected": "HIGH (obvious fraud)"
        },
        {
            "name": "4. Legitimate - High Claim, High Damage",
            "claim": {
                "external_claim_number": "TEST-004",
                "accident_date": "2024-11-12",
                "date_reported": "2024-11-13",  # 1 day delay
                "accident_location": "New York, NY",
                "claimed_amount": 15000.0,
                "police_report_available": True,
                "injuries_reported": True,
            },
            "vision": {
                "claim_id": "TEST_004",
                "status": "success",
                "model_version": "yolo_v1",
                "schema_version": "1.0",
                "processing_time_ms": 1400,
                "images": [{
                    "image": {"bucket": "test", "key": "test.jpg"},
                    "status": "success",
                    "detections": [
                        {
                            "damage_type": "glass_shatter",
                            "confidence": 0.95,
                            "bounding_box": {"x_min": 0.0, "y_min": 0.0, "x_max": 0.9, "y_max": 0.9}
                        },
                        {
                            "damage_type": "dent",
                            "confidence": 0.88,
                            "bounding_box": {"x_min": 0.3, "y_min": 0.5, "x_max": 0.7, "y_max": 0.8}
                        }
                    ],
                    "warnings": []
                }],
                "warnings": []
            },
            "expected": "LOW (legitimate, matched)"
        }
    ]
    
    results = []
    
    for test in test_cases:
        print(f"\n{test['name']}")
        print(f"  Claim: ${test['claim']['claimed_amount']:,.0f}")
        print(f"  Expected: {test['expected']}")
        
        try:
            # Parse contracts
            normalized = NormalizedClaimFields.model_validate(test["claim"])
            vision = VisionResult.model_validate(test["vision"])
            
            # Score
            result = service.score_claim(normalized, vision, test["claim"]["external_claim_number"])
            
            # Extract results
            fraud_score = result.fraud.score if result.fraud else None
            severity_level = result.severity.level if result.severity else None
            severity_score = result.severity.score if result.severity else None
            
            if fraud_score is not None:
                print(f"  Actual: Fraud {fraud_score*100:.1f}% | Severity {severity_level.upper()} ({severity_score*100:.1f}%)")
                
                # Top SHAP reasons
                if result.fraud and result.fraud.risk_factors:
                    print(f"  Top 3 SHAP:")
                    for i, reason in enumerate(result.fraud.risk_factors[:3], 1):
                        print(f"    {i}. {reason}")
                
                results.append({
                    "name": test["name"],
                    "expected": test["expected"],
                    "fraud_score": fraud_score,
                    "severity_level": severity_level,
                    "severity_score": severity_score
                })
            else:
                print(f"  [ERROR] Fraud scoring failed")
                
        except Exception as e:
            print(f"  [ERROR] {e}")
    
    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}\n")
    print(f"{'Test':<50} {'Expected':<20} {'Actual Fraud':<15} {'Match?'}")
    print("-" * 95)
    
    for r in results:
        expected_level = r["expected"].split("(")[0].strip()
        actual_score = r["fraud_score"]
        
        # Determine match
        if "LOW" in expected_level and actual_score < 0.3:
            match = "✅"
        elif "MEDIUM" in expected_level and 0.2 < actual_score < 0.6:
            match = "✅"
        elif "HIGH" in expected_level and actual_score > 0.4:
            match = "✅"
        else:
            match = "❌"
        
        print(f"{r['name']:<50} {r['expected']:<20} {actual_score*100:5.1f}% {match}")


def main():
    print(f"\n{'='*80}")
    print("  Fraud Model Simple Diagnostic")
    print(f"{'='*80}\n")
    
    # Step 1: Validation distribution
    check_validation_distribution()
    
    # Step 2: Mismatch scenarios
    test_mismatch_scenarios()
    
    print(f"\n{'='*80}")
    print("  Diagnostic Complete")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
