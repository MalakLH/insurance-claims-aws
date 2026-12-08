"""
End-to-End Visual Test of AWS ML Pipeline

Tests the complete flow:
1. SageMaker Async Vision Endpoint (insurance-claims-vision:v9)
2. AWS Lambda Scoring Function (insurance-claims-scoring-fn)
3. Visual annotation with OpenCV
4. Guaranteed cleanup in finally block
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import boto3
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Configuration
REGION = "us-east-1"
DEFAULT_IMAGE = "Dataset/CarDD_release/CarDD_COCO/test2017/000012.jpg"
OUTPUT_DIR = "outputs"
OUTPUT_IMAGE = "e2e_aws_result.jpg"

# Color palette for damage types
DAMAGE_COLORS = {
    "dent": (0, 255, 255),      # Yellow
    "scratch": (255, 0, 255),   # Magenta
    "crack": (255, 165, 0),     # Orange
    "glass_shatter": (0, 0, 255),  # Red
    "lamp_broken": (0, 255, 0),    # Green
    "tire_flat": (255, 0, 0),      # Blue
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


def deploy_sagemaker_endpoint(sagemaker_client, account_id, role_arn):
    """Deploy temporary SageMaker async endpoint."""
    print_banner("STEP 1: Deploy SageMaker Async Vision Endpoint", "cyan")
    
    image_uri = f"{account_id}.dkr.ecr.{REGION}.amazonaws.com/insurance-claims-vision:v9"
    model_name = f"vision-e2e-test-{int(time.time())}"
    endpoint_config_name = f"{model_name}-config"
    endpoint_name = f"{model_name}-endpoint"
    
    # Create model
    print(f"[*] Creating model: {model_name}")
    sagemaker_client.create_model(
        ModelName=model_name,
        ExecutionRoleArn=role_arn,
        PrimaryContainer={"Image": image_uri, "Mode": "SingleModel"},
    )
    print(f"[OK] Model created")
    
    # Create endpoint config
    print(f"[*] Creating endpoint config: {endpoint_config_name}")
    sagemaker_client.create_endpoint_config(
        EndpointConfigName=endpoint_config_name,
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "ModelName": model_name,
                "InstanceType": "ml.m5.large",
                "InitialInstanceCount": 1,
            }
        ],
        AsyncInferenceConfig={
            "OutputConfig": {
                "S3OutputPath": f"s3://sagemaker-{REGION}-{account_id}/e2e-manual-test/output/",
            },
            "ClientConfig": {"MaxConcurrentInvocationsPerInstance": 1},
        },
    )
    print(f"[OK] Endpoint config created")
    
    # Create endpoint
    print(f"[*] Creating endpoint: {endpoint_name}")
    sagemaker_client.create_endpoint(
        EndpointName=endpoint_name, EndpointConfigName=endpoint_config_name
    )
    print(f"[OK] Endpoint creation initiated")
    
    # Wait for InService
    print(f"[*] Waiting for endpoint to be InService (3-5 minutes)...")
    start_wait = time.time()
    
    while True:
        response = sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
        status = response["EndpointStatus"]
        elapsed = time.time() - start_wait
        
        if status == "InService":
            print(f"[OK] Endpoint InService after {elapsed:.1f}s")
            break
        elif status == "Failed":
            print(f"[ERROR] Endpoint creation failed: {response.get('FailureReason')}")
            raise RuntimeError("Endpoint creation failed")
        
        if int(elapsed) % 30 == 0:
            print(f"  ...waiting ({int(elapsed)}s elapsed, status: {status})")
        
        time.sleep(10)
    
    return endpoint_name, endpoint_config_name, model_name


def upload_and_invoke_sagemaker(s3_client, runtime_client, endpoint_name, image_path, account_id):
    """Upload image to S3 and invoke SageMaker async endpoint."""
    print_banner("STEP 2: Upload Image & Invoke SageMaker Vision", "cyan")
    
    bucket = f"sagemaker-{REGION}-{account_id}"
    input_key = "e2e-manual-test/input.jpg"
    
    # Upload image
    print(f"[*] Uploading {image_path} to S3...")
    s3_client.upload_file(image_path, bucket, input_key)
    input_uri = f"s3://{bucket}/{input_key}"
    print(f"[OK] Uploaded to {input_uri}")
    
    # Invoke async endpoint
    print(f"[*] Invoking SageMaker async endpoint...")
    start_invoke = time.time()
    
    response = runtime_client.invoke_endpoint_async(
        EndpointName=endpoint_name,
        InputLocation=input_uri,
        ContentType="image/jpeg",
    )
    
    output_location = response["OutputLocation"]
    invoke_time = time.time() - start_invoke
    print(f"[OK] Invocation submitted in {invoke_time:.2f}s")
    print(f"    Output location: {output_location}")
    
    # Poll for result
    output_key = output_location.replace(f"s3://{bucket}/", "")
    print(f"[*] Polling for result (timeout 120s)...")
    
    poll_start = time.time()
    max_wait = 120
    
    while time.time() - poll_start < max_wait:
        try:
            obj = s3_client.get_object(Bucket=bucket, Key=output_key)
            vision_result = json.loads(obj["Body"].read().decode("utf-8"))
            total_time = time.time() - start_invoke
            
            print(f"[OK] Result received after {total_time:.1f}s")
            print(f"\n=== VisionResult Summary ===")
            print(f"Status: {vision_result['status']}")
            print(f"Model: {vision_result['model_version']}")
            print(f"Images processed: {len(vision_result['images'])}")
            
            total_detections = sum(
                len(img["detections"]) for img in vision_result["images"]
            )
            print(f"Total detections: {total_detections}")
            
            if total_detections > 0:
                print(f"\nDetected damage:")
                for img in vision_result["images"]:
                    for det in img["detections"]:
                        print(
                            f"  - {det['damage_type']}: {det['confidence']:.3f} "
                            f"(bbox: [{det['bounding_box']['x_min']:.3f}, "
                            f"{det['bounding_box']['y_min']:.3f}, "
                            f"{det['bounding_box']['x_max']:.3f}, "
                            f"{det['bounding_box']['y_max']:.3f}])"
                        )
            
            return vision_result
            
        except s3_client.exceptions.NoSuchKey:
            elapsed = time.time() - poll_start
            if int(elapsed) % 10 == 0 and int(elapsed) > 0:
                print(f"  ...waiting ({int(elapsed)}s elapsed)")
            time.sleep(2)
    
    raise TimeoutError(f"Result not ready after {max_wait}s")


def invoke_lambda_scoring(lambda_client, vision_result):
    """Invoke Lambda scoring function with high-mismatch claim."""
    print_banner("STEP 3: Invoke Lambda Scoring Function", "cyan")
    
    # High-mismatch claim (major damage claimed, minor visual damage detected)
    payload = {
        "claim": {
            "external_claim_number": "E2E-TEST-001",
            "accident_date": "2024-01-15",
            "date_reported": "2024-02-20",  # 36 days delay
            "accident_location": "Los Angeles, CA",
            "claimed_amount": 24500.0,  # High claim amount
            "police_report_available": False,  # No police report
            "injuries_reported": False,
        },
        "vision_result": vision_result,
    }
    
    print(f"[*] Invoking Lambda with high-mismatch claim...")
    print(f"    Claim amount: ${payload['claim']['claimed_amount']:,.2f}")
    print(f"    Report delay: 36 days")
    print(f"    Police report: No")
    
    start_invoke = time.time()
    
    response = lambda_client.invoke(
        FunctionName="insurance-claims-scoring-fn",
        InvocationType="RequestResponse",
        Payload=json.dumps(payload),
    )
    
    invoke_time = time.time() - start_invoke
    
    result_payload = json.loads(response["Payload"].read())
    
    if result_payload.get("statusCode") != 200:
        print(f"[ERROR] Lambda returned error: {result_payload}")
        raise RuntimeError("Lambda invocation failed")
    
    scoring_result = json.loads(result_payload["body"])
    
    print(f"[OK] Lambda invocation completed in {invoke_time:.2f}s")
    print(f"\n=== ScoringResult Summary ===")
    print(f"Status: {scoring_result['status']}")
    print(f"Processing time: {scoring_result['processing_time_ms']}ms")
    
    if scoring_result.get("severity"):
        severity = scoring_result["severity"]
        print(f"\nSeverity:")
        print(f"  Level: {severity['level'].upper()}")
        print(f"  Score: {severity['score']:.3f} ({severity['score']*100:.1f}%)")
        print(f"  Confidence: {severity.get('confidence', 0):.3f}")
    
    if scoring_result.get("fraud"):
        fraud = scoring_result["fraud"]
        print(f"\nFraud:")
        print(f"  Probability: {fraud['score']:.3f} ({fraud['score']*100:.1f}%)")
        print(f"  Confidence: {fraud.get('confidence', 0):.3f}")
        
        if fraud.get("risk_factors"):
            print(f"\nTop SHAP Reason Codes:")
            for i, reason in enumerate(fraud["risk_factors"][:5], 1):
                print(f"  [{i}] {reason}")
    
    return scoring_result


def draw_annotated_image(image_path, vision_result, scoring_result, output_path):
    """Draw bounding boxes and summary banner on image."""
    print_banner("STEP 4: Create Annotated Visual Output", "cyan")
    
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    height, width = img.shape[:2]
    print(f"[*] Image dimensions: {width}x{height}")
    
    # Draw bounding boxes
    detections_drawn = 0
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
            
            # Get color for damage type
            color = DAMAGE_COLORS.get(damage_type, (255, 255, 255))
            
            # Draw rectangle
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            
            # Draw label background
            label = f"{damage_type}: {confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(
                img,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0], y1),
                color,
                -1,
            )
            
            # Draw label text
            cv2.putText(
                img,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2,
            )
            
            detections_drawn += 1
    
    print(f"[OK] Drew {detections_drawn} bounding boxes")
    
    # Create banner with PIL for better text rendering
    banner_height = 150
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    
    # Create new image with banner space
    new_img = Image.new("RGB", (width, height + banner_height), (255, 255, 255))
    new_img.paste(pil_img, (0, banner_height))
    
    # Draw banner
    draw = ImageDraw.Draw(new_img)
    
    try:
        font_large = ImageFont.truetype("arial.ttf", 24)
        font_small = ImageFont.truetype("arial.ttf", 16)
    except:
        font_large = ImageFont.load_default()
        font_small = ImageFont.load_default()
    
    # Banner title
    draw.text((10, 10), "AWS ML Pipeline E2E Test", fill=(0, 0, 0), font=font_large)
    draw.text(
        (10, 40),
        f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        fill=(100, 100, 100),
        font=font_small,
    )
    
    # Severity
    if scoring_result.get("severity"):
        severity = scoring_result["severity"]
        severity_text = f"Visual Severity: {severity['level'].upper()} ({severity['score']*100:.1f}%)"
        severity_color = (0, 150, 0) if severity["level"] == "low" else (200, 100, 0)
        draw.text((10, 70), severity_text, fill=severity_color, font=font_small)
    
    # Fraud
    if scoring_result.get("fraud"):
        fraud = scoring_result["fraud"]
        fraud_text = f"Fraud Risk: {fraud['score']*100:.1f}%"
        fraud_color = (200, 0, 0) if fraud["score"] > 0.5 else (0, 150, 0)
        draw.text((10, 95), fraud_text, fill=fraud_color, font=font_small)
        
        # Top SHAP reason
        if fraud.get("risk_factors"):
            top_reason = fraud["risk_factors"][0]
            reason_text = f"Top Driver: {top_reason[:50]}"
            draw.text((10, 120), reason_text, fill=(50, 50, 50), font=font_small)
    
    # Convert back to OpenCV format and save
    final_img = cv2.cvtColor(np.array(new_img), cv2.COLOR_RGB2BGR)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    cv2.imwrite(output_path, final_img)
    print(f"[OK] Saved annotated image to {output_path}")
    
    return output_path


def cleanup_sagemaker(sagemaker_client, endpoint_name, endpoint_config_name, model_name):
    """Delete SageMaker resources."""
    print_banner("STEP 5: Cleanup SageMaker Resources", "yellow")
    
    try:
        print(f"[*] Deleting endpoint: {endpoint_name}")
        sagemaker_client.delete_endpoint(EndpointName=endpoint_name)
        print(f"[OK] Endpoint deleted")
    except Exception as e:
        print(f"[WARN] Could not delete endpoint: {e}")
    
    try:
        print(f"[*] Deleting endpoint config: {endpoint_config_name}")
        sagemaker_client.delete_endpoint_config(EndpointConfigName=endpoint_config_name)
        print(f"[OK] Endpoint config deleted")
    except Exception as e:
        print(f"[WARN] Could not delete endpoint config: {e}")
    
    try:
        print(f"[*] Deleting model: {model_name}")
        sagemaker_client.delete_model(ModelName=model_name)
        print(f"[OK] Model deleted")
    except Exception as e:
        print(f"[WARN] Could not delete model: {e}")
    
    # Verify cleanup
    try:
        endpoints = sagemaker_client.list_endpoints()
        active_endpoints = [
            ep["EndpointName"]
            for ep in endpoints["Endpoints"]
            if ep["EndpointStatus"] != "Deleting"
        ]
        
        if active_endpoints:
            print(f"[WARN] Active endpoints remaining: {active_endpoints}")
        else:
            print(f"[OK] All endpoints cleaned up")
    except Exception as e:
        print(f"[WARN] Could not verify cleanup: {e}")


def main():
    parser = argparse.ArgumentParser(description="E2E AWS ML Pipeline Visual Test")
    parser.add_argument(
        "--image",
        default=DEFAULT_IMAGE,
        help=f"Path to test image (default: {DEFAULT_IMAGE})",
    )
    parser.add_argument(
        "--skip-open",
        action="store_true",
        help="Skip opening the output image automatically",
    )
    
    args = parser.parse_args()
    
    # Verify image exists
    if not os.path.exists(args.image):
        print(f"[ERROR] Image not found: {args.image}")
        sys.exit(1)
    
    # Initialize AWS clients
    sts_client = boto3.client("sts", region_name=REGION)
    sagemaker_client = boto3.client("sagemaker", region_name=REGION)
    runtime_client = boto3.client("sagemaker-runtime", region_name=REGION)
    s3_client = boto3.client("s3", region_name=REGION)
    lambda_client = boto3.client("lambda", region_name=REGION)
    
    # Get account info
    account_id = sts_client.get_caller_identity()["Account"]
    role_arn = f"arn:aws:iam::{account_id}:role/LabRole"
    
    print_banner("AWS ML Pipeline End-to-End Visual Test", "green")
    print(f"Region: {REGION}")
    print(f"Account: {account_id}")
    print(f"Test Image: {args.image}")
    print(f"Output: {OUTPUT_DIR}/{OUTPUT_IMAGE}")
    
    endpoint_name = None
    endpoint_config_name = None
    model_name = None
    
    try:
        # Step 1: Deploy SageMaker endpoint
        endpoint_name, endpoint_config_name, model_name = deploy_sagemaker_endpoint(
            sagemaker_client, account_id, role_arn
        )
        
        # Step 2: Upload image and invoke SageMaker
        vision_result = upload_and_invoke_sagemaker(
            s3_client, runtime_client, endpoint_name, args.image, account_id
        )
        
        # Step 3: Invoke Lambda scoring
        scoring_result = invoke_lambda_scoring(lambda_client, vision_result)
        
        # Step 4: Create annotated image
        output_path = os.path.join(OUTPUT_DIR, OUTPUT_IMAGE)
        final_image = draw_annotated_image(
            args.image, vision_result, scoring_result, output_path
        )
        
        # Open image
        if not args.skip_open:
            print(f"\n[*] Opening {final_image}...")
            try:
                os.startfile(final_image)
                print(f"[OK] Image opened")
            except Exception as e:
                print(f"[WARN] Could not open image: {e}")
        
        print_banner("E2E Test Complete!", "green")
        print(f"✓ SageMaker Vision: {len(vision_result['images'])} images, "
              f"{sum(len(img['detections']) for img in vision_result['images'])} detections")
        print(f"✓ Lambda Scoring: {scoring_result['status']}, "
              f"severity={scoring_result['severity']['level']}, "
              f"fraud={scoring_result['fraud']['score']*100:.1f}%")
        print(f"✓ Annotated image saved to: {final_image}")
        
    finally:
        # Guaranteed cleanup
        if endpoint_name:
            cleanup_sagemaker(
                sagemaker_client, endpoint_name, endpoint_config_name, model_name
            )
        
        print_banner("Cleanup Complete - Lambda Still Running ($0 Idle Cost)", "green")


if __name__ == "__main__":
    main()
