"""
Batch Lambda Comparison Benchmark

Runs local YOLOv11n inference + live AWS Lambda scoring on 6 diverse test cases
without spinning up SageMaker (virtually $0 cost).

Outputs:
- Individual annotated images: outputs/batch_comparison/<name>_result.jpg
- Combined 2x3 grid: outputs/batch_comparison/all_cases_grid.jpg
- Markdown comparison table
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Any

import boto3
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.vision.detector import DamageDetector

# Configuration
REGION = "us-east-1"
LAMBDA_FUNCTION = "insurance-claims-scoring-fn"
MODEL_PATH = "artifacts/yolo_cardd_v1/weights/best.pt"
TEST_CASES_JSON = "outputs/selected_test_cases.json"
IMAGE_DIR = "Dataset/CarDD_release/CarDD_COCO/test2017"
OUTPUT_DIR = "outputs/batch_comparison"

# Color palette for damage types
DAMAGE_COLORS = {
    "dent": (0, 255, 255),          # Yellow
    "scratch": (255, 0, 255),       # Magenta
    "crack": (255, 165, 0),         # Orange
    "glass_shatter": (0, 0, 255),   # Red
    "lamp_broken": (0, 255, 0),     # Green
    "tire_flat": (255, 0, 0),       # Blue
}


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


def create_claim_scenario(case_name: str, severity: str, visual_severity_score: float) -> Dict[str, Any]:
    """
    Create realistic claim scenarios for each test case.
    Mix of legitimate claims and suspicious fraud cases.
    Only includes fields accepted by Lambda API.
    """
    scenarios = {
        "Minor - Tire Flat": {
            # Legitimate: low claim, matches visual damage
            "external_claim_number": "CLAIM-001",
            "accident_date": "2024-11-15",
            "date_reported": "2024-11-16",  # 1 day delay
            "accident_location": "San Francisco, CA",
            "claimed_amount": 350.0,  # Reasonable for tire repair
            "police_report_available": False,  # Normal for minor damage
            "injuries_reported": False,
        },
        "Severe - Glass Shatter": {
            # Suspicious: inflated claim for visual damage
            "external_claim_number": "CLAIM-002",
            "accident_date": "2024-10-01",
            "date_reported": "2024-11-20",  # 50 days delay!
            "accident_location": "Miami, FL",
            "claimed_amount": 28500.0,  # Very high for glass damage
            "police_report_available": False,  # Suspicious for high claim
            "injuries_reported": True,  # Escalates claim
        },
        "Moderate - Dent": {
            # Legitimate: moderate claim, matches visual damage
            "external_claim_number": "CLAIM-003",
            "accident_date": "2024-11-10",
            "date_reported": "2024-11-11",  # 1 day delay
            "accident_location": "Chicago, IL",
            "claimed_amount": 2800.0,  # Reasonable for dent repair
            "police_report_available": True,  # Good sign
            "injuries_reported": False,
        },
        "Minor - Scratch": {
            # Suspicious: massively inflated claim for tiny scratch
            "external_claim_number": "CLAIM-004",
            "accident_date": "2024-10-10",
            "date_reported": "2024-11-15",  # 36 days delay
            "accident_location": "Los Angeles, CA",
            "claimed_amount": 18500.0,  # Absurd for small scratch
            "police_report_available": False,
            "injuries_reported": False,
        },
        "Moderate - Lamp Broken": {
            # Legitimate: fair claim for lamp damage
            "external_claim_number": "CLAIM-005",
            "accident_date": "2024-11-18",
            "date_reported": "2024-11-19",  # 1 day delay
            "accident_location": "Seattle, WA",
            "claimed_amount": 1850.0,  # Reasonable for lamp replacement
            "police_report_available": True,
            "injuries_reported": False,
        },
        "Severe - Multi-Damage": {
            # Legitimate: high claim but justified by severe multi-damage
            "external_claim_number": "CLAIM-006",
            "accident_date": "2024-11-12",
            "date_reported": "2024-11-13",  # 1 day delay
            "accident_location": "New York, NY",
            "claimed_amount": 12500.0,  # High but reasonable for severe damage
            "police_report_available": True,  # Good for high claim
            "injuries_reported": True,  # Expected for severe collision
        }
    }
    
    base_claim = scenarios.get(case_name, scenarios["Minor - Tire Flat"])
    
    # Add expected fraud level for display (not sent to Lambda)
    fraud_expected_map = {
        "Minor - Tire Flat": "LOW",
        "Severe - Glass Shatter": "HIGH",
        "Moderate - Dent": "LOW",
        "Minor - Scratch": "HIGH",
        "Moderate - Lamp Broken": "LOW",
        "Severe - Multi-Damage": "LOW"
    }
    
    description_map = {
        "Minor - Tire Flat": "Legitimate minor claim",
        "Severe - Glass Shatter": "Suspicious: inflated claim, long delay, new customer",
        "Moderate - Dent": "Legitimate moderate claim with police report",
        "Minor - Scratch": "Suspicious: massive overcharge for minor scratch",
        "Moderate - Lamp Broken": "Legitimate lamp damage claim",
        "Severe - Multi-Damage": "Legitimate severe collision with multiple damages"
    }
    
    return {
        "claim": base_claim,
        "fraud_expected": fraud_expected_map.get(case_name, "UNKNOWN"),
        "description": description_map.get(case_name, "N/A")
    }


def run_local_yolo(detector: DamageDetector, image_path: str, claim_id: str) -> Dict[str, Any]:
    """Run local YOLO inference on image."""
    result = detector.detect(claim_id=claim_id, image_sources=[image_path])
    
    # Convert to dict matching Lambda's expected VisionResult structure
    return {
        "claim_id": result.claim_id,
        "status": result.status,
        "model_version": result.model_version,
        "schema_version": result.schema_version,
        "processing_time_ms": result.processing_time_ms,
        "images": [
            {
                "image": {
                    "bucket": img.image.bucket if hasattr(img.image, 'bucket') else "local",
                    "key": img.image.key if hasattr(img.image, 'key') else image_path
                },
                "status": img.status,
                "detections": [
                    {
                        "damage_type": det.damage_type,
                        "confidence": det.confidence,
                        "bounding_box": {
                            "x_min": det.bounding_box.x_min,
                            "y_min": det.bounding_box.y_min,
                            "x_max": det.bounding_box.x_max,
                            "y_max": det.bounding_box.y_max,
                        }
                    }
                    for det in img.detections
                ],
                "warnings": img.warnings
            }
            for img in result.images
        ],
        "warnings": result.warnings
    }


def invoke_lambda_scoring(lambda_client, vision_result: Dict[str, Any], claim: Dict[str, Any]) -> tuple:
    """Invoke live AWS Lambda and return (result, latency_ms)."""
    payload = {
        "claim": claim,
        "vision_result": vision_result
    }
    
    start = time.time()
    response = lambda_client.invoke(
        FunctionName=LAMBDA_FUNCTION,
        InvocationType="RequestResponse",
        Payload=json.dumps(payload)
    )
    latency_ms = (time.time() - start) * 1000
    
    result_payload = json.loads(response["Payload"].read())
    
    if result_payload.get("statusCode") != 200:
        raise RuntimeError(f"Lambda error: {result_payload}")
    
    scoring_result = json.loads(result_payload["body"])
    return scoring_result, latency_ms


def draw_annotated_image(
    image_path: str,
    vision_result: Dict[str, Any],
    scoring_result: Dict[str, Any],
    claim: Dict[str, Any],
    output_path: str,
    case_name: str
):
    """Draw bounding boxes and info banner on image."""
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    height, width = img.shape[:2]
    
    # Draw bounding boxes
    for image_result in vision_result["images"]:
        for det in image_result["detections"]:
            bbox = det["bounding_box"]
            damage_type = det["damage_type"]
            confidence = det["confidence"]
            
            # Convert normalized coordinates to pixels
            x1 = int(bbox["x_min"] * width)
            y1 = int(bbox["y_min"] * height)
            x2 = int(bbox["x_max"] * width)
            y2 = int(bbox["y_max"] * height)
            
            # Get color
            color = DAMAGE_COLORS.get(damage_type, (255, 255, 255))
            
            # Draw rectangle
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            
            # Draw label with solid background
            label = f"{damage_type}: {confidence:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1
            
            (label_w, label_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
            
            # Solid white background for text
            cv2.rectangle(
                img,
                (x1, y1 - label_h - baseline - 4),
                (x1 + label_w + 4, y1),
                (255, 255, 255),
                -1
            )
            
            # Black text on white background
            cv2.putText(
                img,
                label,
                (x1 + 2, y1 - baseline - 2),
                font,
                font_scale,
                (0, 0, 0),
                thickness
            )
    
    # Create banner with PIL for better text rendering
    banner_height = 180
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    
    # Create new image with banner space
    new_img = Image.new("RGB", (width, height + banner_height), (255, 255, 255))
    new_img.paste(pil_img, (0, banner_height))
    
    # Draw banner
    draw = ImageDraw.Draw(new_img)
    
    try:
        font_title = ImageFont.truetype("arial.ttf", 20)
        font_normal = ImageFont.truetype("arial.ttf", 14)
        font_small = ImageFont.truetype("arial.ttf", 12)
    except:
        font_title = ImageFont.load_default()
        font_normal = ImageFont.load_default()
        font_small = ImageFont.load_default()
    
    # Title
    draw.text((10, 10), case_name, fill=(0, 0, 0), font=font_title)
    
    # Claim info
    claim_text = f"Claimed: ${claim['claimed_amount']:,.0f} | Reported: {claim['date_reported']}"
    draw.text((10, 40), claim_text, fill=(80, 80, 80), font=font_small)
    
    # Visual severity
    severity = scoring_result.get("severity", {})
    severity_text = f"Visual Severity: {severity.get('level', 'N/A').upper()} ({severity.get('score', 0)*100:.1f}%)"
    severity_color = {
        "low": (0, 150, 0),
        "moderate": (200, 150, 0),
        "high": (200, 100, 0),
        "total": (200, 0, 0)
    }.get(severity.get("level", "low"), (100, 100, 100))
    draw.text((10, 65), severity_text, fill=severity_color, font=font_normal)
    
    # Fraud score
    fraud = scoring_result.get("fraud", {})
    fraud_score = fraud.get("score", 0)
    fraud_text = f"Fraud Risk: {fraud_score*100:.1f}%"
    # Fraud score with updated risk thresholds (aligned with guardrails)
    # LOW < 0.25, MEDIUM 0.25-0.50, HIGH >= 0.50
    if fraud_score >= 0.50:
        fraud_color = (200, 0, 0)  # Red for high risk
        risk_label = "HIGH RISK"
    elif fraud_score >= 0.25:
        fraud_color = (200, 100, 0)  # Orange for moderate
        risk_label = "MODERATE"
    else:
        fraud_color = (0, 150, 0)  # Green for low risk
        risk_label = "LOW RISK"
    
    draw.text((10, 90), f"{fraud_text} - {risk_label}", fill=fraud_color, font=font_normal)
    
    # Top SHAP reason
    if fraud.get("risk_factors"):
        top_reason = fraud["risk_factors"][0]
        # Truncate if too long
        if len(top_reason) > 60:
            top_reason = top_reason[:57] + "..."
        reason_text = f"Top Driver: {top_reason}"
        draw.text((10, 115), reason_text, fill=(50, 50, 50), font=font_small)
    
    # Expected vs actual
    expected = claim.get("fraud_expected", "UNKNOWN")
    expected_text = f"Expected: {expected} | Description: {claim.get('description', 'N/A')}"
    draw.text((10, 140), expected_text, fill=(100, 100, 100), font=font_small)
    
    # Mismatch indicator
    visual_severity = severity.get("score", 0) * 100
    claimed_amount = claim["claimed_amount"]
    
    # Simple mismatch heuristic
    if claimed_amount > 15000 and visual_severity < 30:
        mismatch_text = "⚠ MISMATCH: High claim vs low visual damage"
        draw.text((10, 160), mismatch_text, fill=(200, 0, 0), font=font_normal)
    elif claimed_amount < 1000 and visual_severity > 60:
        mismatch_text = "⚠ MISMATCH: Low claim vs high visual damage"
        draw.text((10, 160), mismatch_text, fill=(200, 100, 0), font=font_normal)
    
    # Convert back to OpenCV and save
    final_img = cv2.cvtColor(np.array(new_img), cv2.COLOR_RGB2BGR)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, final_img)
    
    return output_path


def create_grid_collage(image_paths: List[str], output_path: str):
    """Create 2x3 grid collage of all annotated images."""
    # Load images
    images = [cv2.imread(p) for p in image_paths]
    
    # Resize all to same height (keep aspect ratio)
    target_height = 500
    resized = []
    for img in images:
        h, w = img.shape[:2]
        new_width = int(w * target_height / h)
        resized.append(cv2.resize(img, (new_width, target_height)))
    
    # Create 2x3 grid
    rows = []
    for i in range(0, 6, 3):
        # Get 3 images for this row
        row_images = resized[i:i+3]
        
        # Pad to same width
        max_width = max(img.shape[1] for img in row_images)
        padded = []
        for img in row_images:
            if img.shape[1] < max_width:
                pad = max_width - img.shape[1]
                img = cv2.copyMakeBorder(img, 0, 0, 0, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            padded.append(img)
        
        # Concatenate horizontally
        row = cv2.hconcat(padded)
        rows.append(row)
    
    # Pad rows to same width before vertical concatenation
    max_row_width = max(row.shape[1] for row in rows)
    padded_rows = []
    for row in rows:
        if row.shape[1] < max_row_width:
            pad = max_row_width - row.shape[1]
            row = cv2.copyMakeBorder(row, 0, 0, 0, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        padded_rows.append(row)
    
    # Concatenate rows vertically
    grid = cv2.vconcat(padded_rows)
    
    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, grid)
    
    return output_path


def main():
    print_banner("Batch Lambda Comparison Benchmark", "green")
    print(f"Model: {MODEL_PATH}")
    print(f"Lambda: {LAMBDA_FUNCTION} ({REGION})")
    print(f"Output: {OUTPUT_DIR}/")
    
    # Load test cases
    if not os.path.exists(TEST_CASES_JSON):
        print(f"[ERROR] Test cases not found: {TEST_CASES_JSON}")
        print("[INFO] Run: python scripts/select_diverse_images.py")
        sys.exit(1)
    
    with open(TEST_CASES_JSON) as f:
        test_cases = json.load(f)
    
    print(f"[INFO] Loaded {len(test_cases)} test cases")
    
    # Initialize detector
    print_banner("STEP 1: Initialize Local YOLO Detector", "cyan")
    print(f"[*] Loading YOLOv11n model: {MODEL_PATH}")
    detector = DamageDetector(MODEL_PATH)
    print(f"[OK] Model loaded")
    
    # Initialize AWS Lambda client
    print_banner("STEP 2: Initialize AWS Lambda Client", "cyan")
    lambda_client = boto3.client("lambda", region_name=REGION)
    print(f"[OK] Connected to {REGION}")
    
    # Process each test case
    results = []
    annotated_images = []
    
    print_banner("STEP 3: Process Test Cases", "cyan")
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n[{i}/6] Processing: {case['name']}")
        print(f"      File: {case['filename']}")
        
        image_path = os.path.join(IMAGE_DIR, case["filename"])
        
        # Check if image exists
        if not os.path.exists(image_path):
            print(f"[WARN] Image not found: {image_path}, skipping")
            continue
        
        # Run local YOLO
        print(f"      [*] Running local YOLO inference...")
        # Use safe claim_id (alphanumeric only)
        safe_claim_id = f"CLAIM_{i:03d}"
        vision_result = run_local_yolo(detector, image_path, safe_claim_id)
        
        detections = vision_result["images"][0]["detections"]
        print(f"      [OK] Detected {len(detections)} damages")
        
        if detections:
            top_detection = max(detections, key=lambda d: d["confidence"])
            print(f"           Top: {top_detection['damage_type']} ({top_detection['confidence']:.3f})")
        
        # Create claim scenario
        claim_data = create_claim_scenario(case["name"], case["severity"], 0.5)
        claim = claim_data["claim"]
        fraud_expected = claim_data["fraud_expected"]
        description = claim_data["description"]
        
        # Invoke Lambda
        print(f"      [*] Invoking AWS Lambda...")
        try:
            scoring_result, latency_ms = invoke_lambda_scoring(lambda_client, vision_result, claim)
            print(f"      [OK] Lambda responded in {latency_ms:.0f}ms")
            
            severity = scoring_result.get("severity", {})
            fraud = scoring_result.get("fraud", {})
            
            print(f"           Severity: {severity.get('level', 'N/A').upper()} ({severity.get('score', 0)*100:.1f}%)")
            print(f"           Fraud: {fraud.get('score', 0)*100:.1f}%")
            
            # Draw annotated image
            output_filename = case["filename"].replace(".jpg", "_result.jpg")
            output_path = os.path.join(OUTPUT_DIR, output_filename)
            
            # Add metadata to claim for display
            claim_with_meta = {**claim, "fraud_expected": fraud_expected, "description": description}
            
            annotated_path = draw_annotated_image(
                image_path,
                vision_result,
                scoring_result,
                claim_with_meta,
                output_path,
                case["name"]
            )
            
            annotated_images.append(annotated_path)
            print(f"      [OK] Saved to {output_path}")
            
            # Store results
            results.append({
                "case_name": case["name"],
                "filename": case["filename"],
                "detections": detections,
                "severity": severity,
                "fraud": fraud,
                "claim": claim_with_meta,
                "latency_ms": latency_ms
            })
            
        except Exception as e:
            print(f"      [ERROR] Lambda invocation failed: {e}")
            continue
    
    # Create grid collage
    if len(annotated_images) == 6:
        print_banner("STEP 4: Create Grid Collage", "cyan")
        grid_path = os.path.join(OUTPUT_DIR, "all_cases_grid.jpg")
        print(f"[*] Creating 2x3 grid collage...")
        create_grid_collage(annotated_images, grid_path)
        print(f"[OK] Saved to {grid_path}")
        
        # Open grid
        print(f"[*] Opening grid collage...")
        try:
            os.startfile(grid_path)
            print(f"[OK] Grid opened")
        except Exception as e:
            print(f"[WARN] Could not open grid: {e}")
    
    # Print comparison table
    print_banner("STEP 5: Comparison Table", "cyan")
    
    print("| # | Image & Scenario | YOLO Detections | Visual Severity | Claimed Amount | Fraud Score | Top SHAP Reason | Lambda Latency |")
    print("|---|------------------|-----------------|-----------------|----------------|-------------|-----------------|----------------|")
    
    for i, result in enumerate(results, 1):
        # Format detections
        detections = result["detections"]
        if detections:
            top_det = max(detections, key=lambda d: d["confidence"])
            det_str = f"{len(detections)}x ({top_det['damage_type']} {top_det['confidence']:.2f})"
        else:
            det_str = "None"
        
        # Format severity
        severity = result["severity"]
        sev_str = f"{severity.get('level', 'N/A').upper()} ({severity.get('score', 0)*100:.1f}%)"
        
        # Format claim
        claim = result["claim"]
        claim_str = f"${claim['claimed_amount']:,.0f}"
        
        # Format fraud
        fraud = result["fraud"]
        fraud_score = fraud.get("score", 0)
        fraud_str = f"{fraud_score*100:.1f}%"
        
        # Risk level (updated thresholds: LOW < 0.25, MEDIUM 0.25-0.50, HIGH >= 0.50)
        if fraud_score >= 0.50:
            fraud_str += " 🔴 HIGH"
        elif fraud_score >= 0.25:
            fraud_str += " 🟡 MOD"
        else:
            fraud_str += " 🟢 LOW"
        
        # Top SHAP
        shap_reasons = fraud.get("risk_factors", [])
        top_shap = shap_reasons[0] if shap_reasons else "N/A"
        if len(top_shap) > 40:
            top_shap = top_shap[:37] + "..."
        
        # Latency
        latency_str = f"{result['latency_ms']:.0f}ms"
        
        # Scenario
        scenario = result["case_name"]
        expected = claim.get("fraud_expected", "?")
        scenario_str = f"{scenario}<br/>Expected: {expected}"
        
        print(f"| {i} | {scenario_str} | {det_str} | {sev_str} | {claim_str} | {fraud_str} | {top_shap} | {latency_str} |")
    
    print_banner("Benchmark Complete!", "green")
    print(f"✓ Processed {len(results)} test cases")
    print(f"✓ Individual images saved to: {OUTPUT_DIR}/")
    if len(annotated_images) == 6:
        print(f"✓ Grid collage saved to: {OUTPUT_DIR}/all_cases_grid.jpg")
    
    if len(results) > 0:
        print(f"\n💰 Estimated Cost: ~${len(results) * 0.0000002:.6f} (virtually $0)")
        print(f"⏱️  Average Lambda Latency: {sum(r['latency_ms'] for r in results) / len(results):.0f}ms")
    else:
        print("\n[WARN] No results to display")


if __name__ == "__main__":
    main()
