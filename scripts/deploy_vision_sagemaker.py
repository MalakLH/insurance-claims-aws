#!/usr/bin/env python3
"""
Deploy Vision Inference Model to AWS SageMaker Async Endpoint.

This script:
1. Builds the Docker image for CPU-only YOLOv11n inference
2. Pushes it to ECR
3. Creates SageMaker Model, EndpointConfig, and Async Endpoint
4. Configures Application Auto Scaling (scale-to-zero with min=0, max=1)
5. Optionally tests the endpoint with a sample image
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import boto3
from botocore.exceptions import ClientError


def get_account_id() -> str:
    """Get AWS account ID."""
    sts = boto3.client("sts")
    return sts.get_caller_identity()["Account"]


def create_ecr_repository(ecr_client, repo_name: str) -> str:
    """
    Create ECR repository if it doesn't exist.

    Returns:
        Repository URI
    """
    try:
        response = ecr_client.create_repository(repositoryName=repo_name)
        print(f"✓ Created ECR repository: {repo_name}")
        return response["repository"]["repositoryUri"]
    except ClientError as e:
        if e.response["Error"]["Code"] == "RepositoryAlreadyExistsException":
            response = ecr_client.describe_repositories(
                repositoryNames=[repo_name]
            )
            print(f"✓ ECR repository already exists: {repo_name}")
            return response["repositories"][0]["repositoryUri"]
        else:
            raise


def build_and_push_image(
    ecr_uri: str, region: str, account_id: str, repo_name: str
) -> str:
    """
    Build Docker image and push to ECR.

    Returns:
        Full ECR image URI with tag
    """
    print("\n=== Building Docker Image ===")
    build_cmd = [
        "docker",
        "build",
        "-t",
        "vision-detector:latest",
        "-f",
        "docker/vision/Dockerfile",
        ".",
    ]
    subprocess.run(build_cmd, check=True)
    print("✓ Docker image built successfully")

    # ECR login
    print("\n=== Logging into ECR ===")
    login_cmd = f"aws ecr get-login-password --region {region} | docker login --username AWS --password-stdin {account_id}.dkr.ecr.{region}.amazonaws.com"
    subprocess.run(login_cmd, shell=True, check=True)
    print("✓ Logged into ECR")

    # Tag image
    image_tag = "latest"
    full_uri = f"{ecr_uri}:{image_tag}"
    tag_cmd = ["docker", "tag", "vision-detector:latest", full_uri]
    subprocess.run(tag_cmd, check=True)
    print(f"✓ Tagged image: {full_uri}")

    # Push image
    print("\n=== Pushing Image to ECR ===")
    push_cmd = ["docker", "push", full_uri]
    subprocess.run(push_cmd, check=True)
    print(f"✓ Pushed image to ECR: {full_uri}")

    return full_uri


def create_sagemaker_model(
    sagemaker_client, model_name: str, role_arn: str, image_uri: str
):
    """Create SageMaker model."""
    try:
        sagemaker_client.create_model(
            ModelName=model_name,
            ExecutionRoleArn=role_arn,
            PrimaryContainer={
                "Image": image_uri,
                "Environment": {
                    "PYTHONUNBUFFERED": "1",
                },
            },
        )
        print(f"✓ Created SageMaker model: {model_name}")
    except ClientError as e:
        if e.response["Error"]["Code"] == "ValidationException":
            if "Cannot create already existing model" in str(e):
                print(f"✓ Model already exists: {model_name}")
            else:
                raise
        else:
            raise


def create_endpoint_config(
    sagemaker_client,
    config_name: str,
    model_name: str,
    s3_output_path: str,
    s3_failure_path: str,
):
    """Create SageMaker endpoint configuration with async inference."""
    try:
        sagemaker_client.create_endpoint_config(
            EndpointConfigName=config_name,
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
                    "S3OutputPath": s3_output_path,
                    "S3FailurePath": s3_failure_path,
                },
                "ClientConfig": {
                    "MaxConcurrentInvocationsPerInstance": 1,
                },
            },
        )
        print(f"✓ Created endpoint config: {config_name}")
    except ClientError as e:
        if e.response["Error"]["Code"] == "ValidationException":
            if "Cannot create already existing endpoint configuration" in str(
                e
            ):
                print(f"✓ Endpoint config already exists: {config_name}")
            else:
                raise
        else:
            raise


def create_endpoint(sagemaker_client, endpoint_name: str, config_name: str):
    """Create and wait for SageMaker endpoint."""
    try:
        sagemaker_client.create_endpoint(
            EndpointName=endpoint_name,
            EndpointConfigName=config_name,
        )
        print(f"✓ Creating endpoint: {endpoint_name}")
    except ClientError as e:
        if e.response["Error"]["Code"] == "ValidationException":
            if "Cannot create already existing endpoint" in str(e):
                print(f"✓ Endpoint already exists: {endpoint_name}")
                return
            else:
                raise
        else:
            raise

    # Wait for endpoint to be in service
    print("\n=== Waiting for Endpoint (this may take 5-10 minutes) ===")
    waiter = sagemaker_client.get_waiter("endpoint_in_service")
    waiter.wait(
        EndpointName=endpoint_name,
        WaiterConfig={
            "Delay": 30,
            "MaxAttempts": 60,
        },
    )
    print(f"✓ Endpoint in service: {endpoint_name}")


def configure_autoscaling(
    endpoint_name: str, region: str, min_capacity: int = 0, max_capacity: int = 1
) -> bool:
    """
    Configure Application Auto Scaling for scale-to-zero.
    
    Returns:
        True if autoscaling was configured successfully, False otherwise
    """
    autoscaling = boto3.client("application-autoscaling", region_name=region)
    resource_id = f"endpoint/{endpoint_name}/variant/AllTraffic"

    # Register scalable target
    try:
        autoscaling.register_scalable_target(
            ServiceNamespace="sagemaker",
            ResourceId=resource_id,
            ScalableDimension="sagemaker:variant:DesiredInstanceCount",
            MinCapacity=min_capacity,
            MaxCapacity=max_capacity,
        )
        print(
            f"✓ Registered autoscaling target (min={min_capacity}, max={max_capacity})"
        )
    except ClientError as e:
        if e.response["Error"]["Code"] == "ValidationException":
            print("✓ Autoscaling target already registered")
        else:
            raise

    # Put scaling policy with custom metric for async endpoints
    policy_name = f"{endpoint_name}-backlog-scaling"
    try:
        autoscaling.put_scaling_policy(
            PolicyName=policy_name,
            ServiceNamespace="sagemaker",
            ResourceId=resource_id,
            ScalableDimension="sagemaker:variant:DesiredInstanceCount",
            PolicyType="TargetTrackingScaling",
            TargetTrackingScalingPolicyConfiguration={
                "TargetValue": 1.0,
                "CustomizedMetricSpecification": {
                    "MetricName": "ApproximateBacklogSizePerInstance",
                    "Namespace": "AWS/SageMaker",
                    "Dimensions": [
                        {"Name": "EndpointName", "Value": endpoint_name},
                        {"Name": "VariantName", "Value": "AllTraffic"},
                    ],
                    "Statistic": "Average",
                },
                "ScaleInCooldown": 300,
                "ScaleOutCooldown": 60,
            },
        )
        print(f"✓ Created autoscaling policy: {policy_name}")
        return True
    except ClientError as e:
        if "already exists" in str(e).lower():
            print(f"✓ Autoscaling policy already exists: {policy_name}")
            return True
        else:
            print(f"✗ Failed to create autoscaling policy: {e}")
            raise


def test_endpoint(
    sagemaker_runtime_client,
    s3_client,
    endpoint_name: str,
    test_image_path: str,
    s3_output_bucket: str,
):
    """Test endpoint with a sample image."""
    print(f"\n=== Testing Endpoint with {test_image_path} ===")

    # Read test image
    image_path = Path(test_image_path)
    if not image_path.exists():
        print(f"✗ Test image not found: {test_image_path}")
        return

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    # Upload input to S3
    input_key = f"sagemaker-async-input/{endpoint_name}/test-{int(time.time())}.jpg"
    s3_client.put_object(
        Bucket=s3_output_bucket, Key=input_key, Body=image_bytes
    )
    input_s3_uri = f"s3://{s3_output_bucket}/{input_key}"
    print(f"✓ Uploaded test image to: {input_s3_uri}")

    # Invoke async endpoint
    response = sagemaker_runtime_client.invoke_endpoint_async(
        EndpointName=endpoint_name,
        InputLocation=input_s3_uri,
        ContentType="image/jpeg",
    )

    output_location = response["OutputLocation"]
    print(f"✓ Invoked endpoint, output will be at: {output_location}")

    # Parse output location
    output_parts = output_location.replace("s3://", "").split("/", 1)
    output_bucket = output_parts[0]
    output_key = output_parts[1]

    # Poll for result
    print("⏳ Polling for result (timeout: 120s)...")
    max_wait = 120
    start = time.time()

    while time.time() - start < max_wait:
        try:
            response = s3_client.get_object(Bucket=output_bucket, Key=output_key)
            result_json = response["Body"].read().decode("utf-8")
            result = json.loads(result_json)

            elapsed = time.time() - start
            print(f"\n✓ Inference completed in {elapsed:.1f}s")
            print("\n=== Inference Result ===")
            print(json.dumps(result, indent=2))

            return result

        except ClientError as e:
            if e.response["Error"]["Code"] == "NoSuchKey":
                time.sleep(5)
            else:
                raise

    print(f"✗ Timeout waiting for result after {max_wait}s")


def main():
    parser = argparse.ArgumentParser(
        description="Deploy Vision Inference Model to SageMaker"
    )
    parser.add_argument(
        "--endpoint-name",
        default="insurance-vision-async",
        help="SageMaker endpoint name",
    )
    parser.add_argument(
        "--ecr-repo",
        default="insurance-claims-vision",
        help="ECR repository name",
    )
    parser.add_argument(
        "--s3-output-bucket",
        help="S3 bucket for async inference output (defaults to account-based name)",
    )
    parser.add_argument(
        "--test-image",
        help="Path to test image for endpoint validation",
    )
    parser.add_argument(
        "--region",
        default="us-east-1",
        help="AWS region",
    )

    args = parser.parse_args()

    try:
        # Get AWS account info
        print("=== AWS Configuration ===")
        account_id = get_account_id()
        region = args.region
        print(f"Account ID: {account_id}")
        print(f"Region: {region}")

        # Derive S3 bucket if not provided
        s3_output_bucket = args.s3_output_bucket or f"sagemaker-{region}-{account_id}"
        print(f"S3 Output Bucket: {s3_output_bucket}")

        # Build role ARN
        role_arn = f"arn:aws:iam::{account_id}:role/LabRole"
        print(f"Execution Role: {role_arn}")

        # Initialize clients
        ecr_client = boto3.client("ecr", region_name=region)
        sagemaker_client = boto3.client("sagemaker", region_name=region)
        sagemaker_runtime_client = boto3.client(
            "sagemaker-runtime", region_name=region
        )
        s3_client = boto3.client("s3", region_name=region)

        # Create ECR repository
        print("\n=== ECR Repository ===")
        ecr_uri = create_ecr_repository(ecr_client, args.ecr_repo)

        # Build and push Docker image
        image_uri = build_and_push_image(
            ecr_uri, region, account_id, args.ecr_repo
        )

        # Create SageMaker resources
        print("\n=== SageMaker Model ===")
        model_name = f"{args.endpoint_name}-model"
        create_sagemaker_model(sagemaker_client, model_name, role_arn, image_uri)

        print("\n=== SageMaker Endpoint Config ===")
        config_name = f"{args.endpoint_name}-config"
        s3_output_path = f"s3://{s3_output_bucket}/sagemaker-async-output/{args.endpoint_name}/"
        s3_failure_path = f"s3://{s3_output_bucket}/sagemaker-async-failure/{args.endpoint_name}/"
        create_endpoint_config(
            sagemaker_client,
            config_name,
            model_name,
            s3_output_path,
            s3_failure_path,
        )

        print("\n=== SageMaker Endpoint ===")
        create_endpoint(sagemaker_client, args.endpoint_name, config_name)

        print("\n=== Auto Scaling Configuration ===")
        autoscaling_success = configure_autoscaling(args.endpoint_name, region, min_capacity=0, max_capacity=1)
        if not autoscaling_success:
            print("⚠ Warning: Autoscaling configuration returned False")


        # Test endpoint if requested
        if args.test_image:
            test_endpoint(
                sagemaker_runtime_client,
                s3_client,
                args.endpoint_name,
                args.test_image,
                s3_output_bucket,
            )

        print("\n" + "=" * 60)
        print("✓ Deployment Complete!")
        print("=" * 60)
        print(f"Endpoint Name: {args.endpoint_name}")
        print(f"Endpoint ARN: arn:aws:sagemaker:{region}:{account_id}:endpoint/{args.endpoint_name}")
        print(f"Model: {model_name}")
        print(f"Config: {config_name}")
        print(f"S3 Output: {s3_output_path}")
        print("=" * 60)

    except subprocess.CalledProcessError as e:
        print(f"\n✗ Command failed: {e}")
        sys.exit(1)
    except ClientError as e:
        print(f"\n✗ AWS API error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
