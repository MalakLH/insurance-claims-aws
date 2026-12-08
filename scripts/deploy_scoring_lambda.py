"""
Deploy AWS Lambda container for fraud and severity scoring.

This script:
1. Creates ECR repository if needed
2. Builds Docker image with buildx for linux/amd64
3. Pushes image to ECR
4. Creates or updates Lambda function
5. Tests with realistic Step Functions payload
6. Reports cold-start and warm invoke latency, SHAP reason codes
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

# Configuration
DEFAULT_FUNCTION_NAME = "insurance-claims-scoring-fn"
DEFAULT_ECR_REPO = "insurance-claims-scoring"
DEFAULT_REGION = "us-east-1"
IMAGE_TAG = "v1"
LAMBDA_MEMORY_MB = 1024
LAMBDA_TIMEOUT_SEC = 30


def create_ecr_repo_if_needed(ecr_client, repo_name: str) -> str:
    """Create ECR repository if it doesn't exist, return repository URI."""
    try:
        response = ecr_client.describe_repositories(repositoryNames=[repo_name])
        repo_uri = response["repositories"][0]["repositoryUri"]
        print(f"[OK] ECR repository exists: {repo_uri}")
        return repo_uri
    except ecr_client.exceptions.RepositoryNotFoundException:
        print(f"[*] Creating ECR repository: {repo_name}")
        response = ecr_client.create_repository(
            repositoryName=repo_name,
            imageScanningConfiguration={"scanOnPush": True},
        )
        repo_uri = response["repository"]["repositoryUri"]
        print(f"[OK] ECR repository created: {repo_uri}")
        return repo_uri


def build_and_push_image(repo_uri: str, region: str) -> str:
    """Build Docker image and push to ECR, return full image URI with tag."""
    print(f"\n[*] Building Docker image for linux/amd64...")

    # Build with buildx for Lambda compatibility
    build_cmd = [
        "docker",
        "buildx",
        "build",
        "--platform",
        "linux/amd64",
        "--provenance=false",
        "--load",
        "-t",
        f"scoring-lambda:{IMAGE_TAG}",
        "-f",
        "docker/scoring/Dockerfile",
        ".",
    ]

    result = subprocess.run(build_cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if result.returncode != 0:
        print(f"[ERROR] Docker build failed:")
        if result.stderr:
            print(result.stderr[:2000])  # Limit output to avoid encoding issues
        sys.exit(1)

    print(f"[OK] Docker image built: scoring-lambda:{IMAGE_TAG}")

    # Login to ECR
    print(f"\n[*] Logging into ECR...")
    account_id = repo_uri.split(".")[0]
    login_cmd = f"aws ecr get-login-password --region {region} | docker login --username AWS --password-stdin {account_id}.dkr.ecr.{region}.amazonaws.com"

    result = subprocess.run(login_cmd, shell=True, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if result.returncode != 0:
        print(f"[ERROR] ECR login failed:")
        print(result.stderr)
        sys.exit(1)

    print(f"[OK] Logged into ECR")

    # Tag image
    image_uri = f"{repo_uri}:{IMAGE_TAG}"
    tag_cmd = ["docker", "tag", f"scoring-lambda:{IMAGE_TAG}", image_uri]

    result = subprocess.run(tag_cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if result.returncode != 0:
        print(f"[ERROR] Docker tag failed:")
        print(result.stderr)
        sys.exit(1)

    print(f"[*] Tagged image: {image_uri}")

    # Push image
    print(f"\n[*] Pushing image to ECR (this may take 1-2 minutes)...")
    push_cmd = ["docker", "push", image_uri]

    result = subprocess.run(push_cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if result.returncode != 0:
        print(f"[ERROR] Docker push failed:")
        print(result.stderr)
        sys.exit(1)

    print(f"[OK] Image pushed to ECR: {image_uri}")
    return image_uri


def create_or_update_lambda(
    lambda_client, function_name: str, image_uri: str, role_arn: str
) -> str:
    """Create or update Lambda function, return function ARN."""
    try:
        # Check if function exists
        response = lambda_client.get_function(FunctionName=function_name)
        function_arn = response["Configuration"]["FunctionArn"]

        print(f"\n[*] Lambda function exists, updating...")

        # Update function code
        lambda_client.update_function_code(
            FunctionName=function_name, ImageUri=image_uri
        )

        print(f"[OK] Function code updated")

        # Update function configuration
        lambda_client.update_function_configuration(
            FunctionName=function_name,
            MemorySize=LAMBDA_MEMORY_MB,
            Timeout=LAMBDA_TIMEOUT_SEC,
            Environment={
                "Variables": {"ARTIFACTS_DIR": "/var/task/artifacts/fraud_xgb_v1"}
            },
        )

        print(f"[OK] Function configuration updated")

    except lambda_client.exceptions.ResourceNotFoundException:
        print(f"\n[*] Creating Lambda function: {function_name}")

        response = lambda_client.create_function(
            FunctionName=function_name,
            Role=role_arn,
            Code={"ImageUri": image_uri},
            PackageType="Image",
            MemorySize=LAMBDA_MEMORY_MB,
            Timeout=LAMBDA_TIMEOUT_SEC,
            Environment={
                "Variables": {"ARTIFACTS_DIR": "/var/task/artifacts/fraud_xgb_v1"}
            },
        )

        function_arn = response["FunctionArn"]
        print(f"[OK] Lambda function created: {function_arn}")

    # Wait for function to become active
    print(f"\n[*] Waiting for function to become active...")
    max_wait = 60
    start_wait = time.time()

    while time.time() - start_wait < max_wait:
        response = lambda_client.get_function(FunctionName=function_name)
        state = response["Configuration"]["State"]

        if state == "Active":
            elapsed = time.time() - start_wait
            print(f"[OK] Function active after {elapsed:.1f}s")
            break
        elif state == "Failed":
            print(f"[ERROR] Function state is Failed")
            sys.exit(1)

        time.sleep(2)
    else:
        print(f"[WARN] Function did not become active within {max_wait}s")

    return function_arn


def test_invoke_lambda(lambda_client, function_name: str):
    """Test Lambda function with realistic payload, measure cold and warm latency."""
    print(f"\n[*] Testing Lambda function with Step Functions payload...")

    # Realistic test payload
    test_payload = {
        "claim": {
            "external_claim_number": "TEST-001",
            "accident_date": "2024-01-15",
            "date_reported": "2024-01-20",
            "accident_location": "Los Angeles, CA",
            "claimed_amount": 5000.0,
            "police_report_available": True,
            "injuries_reported": False,
        },
        "vision_result": {
            "claim_id": "TEST-001",
            "status": "success",
            "model_version": "yolo_cardd_v1",
            "images": [
                {
                    "image": {"bucket": "test-bucket", "key": "damage.jpg"},
                    "status": "success",
                    "detections": [
                        {
                            "damage_type": "dent",
                            "confidence": 0.85,
                            "bounding_box": {
                                "x_min": 0.2,
                                "y_min": 0.3,
                                "x_max": 0.5,
                                "y_max": 0.6,
                            },
                        }
                    ],
                    "warnings": [],
                }
            ],
            "overall_confidence": 0.85,
            "warnings": [],
            "raw_result": None,
            "processing_time_ms": 150,
        },
    }

    # Cold start invoke
    print(f"\n[1] Cold start invoke...")
    start_cold = time.time()

    response = lambda_client.invoke(
        FunctionName=function_name,
        InvocationType="RequestResponse",
        Payload=json.dumps(test_payload),
    )

    cold_latency = time.time() - start_cold

    # Parse response
    response_payload = json.loads(response["Payload"].read())

    if response["StatusCode"] != 200:
        print(f"[ERROR] Lambda invocation failed: {response}")
        sys.exit(1)

    if response_payload.get("statusCode") != 200:
        print(f"[ERROR] Handler returned error: {response_payload}")
        sys.exit(1)

    result = json.loads(response_payload["body"])

    print(f"[OK] Cold start latency: {cold_latency:.2f}s")
    print(f"    Status: {result['status']}")
    print(f"    Severity: {result.get('severity', {}).get('level', 'N/A')}")
    print(
        f"    Fraud score: {result.get('fraud', {}).get('score', 'N/A'):.3f}"
        if result.get("fraud")
        else "    Fraud score: N/A"
    )

    # Print SHAP reason codes
    if result.get("fraud") and result["fraud"].get("risk_factors"):
        print(f"    Top SHAP reason codes:")
        for i, reason in enumerate(result["fraud"]["risk_factors"][:3], 1):
            print(f"      [{i}] {reason}")

    # Warm invoke
    print(f"\n[2] Warm invoke (cached model)...")
    start_warm = time.time()

    response = lambda_client.invoke(
        FunctionName=function_name,
        InvocationType="RequestResponse",
        Payload=json.dumps(test_payload),
    )

    warm_latency = time.time() - start_warm

    print(f"[OK] Warm latency: {warm_latency:.2f}s")
    print(f"    Speedup: {cold_latency / warm_latency:.1f}x faster")


def main():
    parser = argparse.ArgumentParser(
        description="Deploy AWS Lambda container for scoring"
    )
    parser.add_argument(
        "--function-name", default=DEFAULT_FUNCTION_NAME, help="Lambda function name"
    )
    parser.add_argument("--ecr-repo", default=DEFAULT_ECR_REPO, help="ECR repository name")
    parser.add_argument("--region", default=DEFAULT_REGION, help="AWS region")
    parser.add_argument(
        "--no-test-invoke",
        action="store_true",
        help="Skip test invocation after deployment",
    )

    args = parser.parse_args()

    # Initialize AWS clients
    ecr_client = boto3.client("ecr", region_name=args.region)
    lambda_client = boto3.client("lambda", region_name=args.region)
    sts_client = boto3.client("sts", region_name=args.region)

    # Get account ID and construct role ARN
    account_id = sts_client.get_caller_identity()["Account"]
    role_arn = f"arn:aws:iam::{account_id}:role/LabRole"

    print(f"=== AWS Lambda Scoring Deployment ===")
    print(f"Function: {args.function_name}")
    print(f"Region: {args.region}")
    print(f"Account: {account_id}")
    print(f"Role: {role_arn}")

    # Create ECR repo if needed
    repo_uri = create_ecr_repo_if_needed(ecr_client, args.ecr_repo)

    # Build and push image
    image_uri = build_and_push_image(repo_uri, args.region)

    # Create or update Lambda function
    function_arn = create_or_update_lambda(
        lambda_client, args.function_name, image_uri, role_arn
    )

    # Test invoke
    if not args.no_test_invoke:
        test_invoke_lambda(lambda_client, args.function_name)

    print(f"\n=== Deployment Complete ===")
    print(f"ECR Image: {image_uri}")
    print(f"Lambda ARN: {function_arn}")
    print(f"Function: {args.function_name}")


if __name__ == "__main__":
    main()
