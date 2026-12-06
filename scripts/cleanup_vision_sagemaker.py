#!/usr/bin/env python3
"""
Clean up Vision Inference SageMaker resources.

This script removes:
1. Application Auto Scaling policies and targets
2. SageMaker endpoint
3. SageMaker endpoint configuration
4. SageMaker model
5. Optionally, ECR repository and images
"""

import argparse
import sys

import boto3
from botocore.exceptions import ClientError


def deregister_autoscaling(endpoint_name: str, region: str):
    """Deregister Application Auto Scaling resources."""
    autoscaling = boto3.client("application-autoscaling", region_name=region)
    resource_id = f"endpoint/{endpoint_name}/variant/AllTraffic"

    # Delete scaling policies
    try:
        policies = autoscaling.describe_scaling_policies(
            ServiceNamespace="sagemaker",
            ResourceId=resource_id,
            ScalableDimension="sagemaker:variant:DesiredInstanceCount",
        )

        for policy in policies.get("ScalingPolicies", []):
            policy_name = policy["PolicyName"]
            autoscaling.delete_scaling_policy(
                PolicyName=policy_name,
                ServiceNamespace="sagemaker",
                ResourceId=resource_id,
                ScalableDimension="sagemaker:variant:DesiredInstanceCount",
            )
            print(f"✓ Deleted scaling policy: {policy_name}")

    except ClientError as e:
        if e.response["Error"]["Code"] != "ValidationException":
            print(f"⚠ Warning: Failed to delete scaling policies: {e}")

    # Deregister scalable target
    try:
        autoscaling.deregister_scalable_target(
            ServiceNamespace="sagemaker",
            ResourceId=resource_id,
            ScalableDimension="sagemaker:variant:DesiredInstanceCount",
        )
        print(f"✓ Deregistered scalable target")
    except ClientError as e:
        if e.response["Error"]["Code"] == "ObjectNotFoundException":
            print("✓ No scalable target to deregister")
        else:
            print(f"⚠ Warning: Failed to deregister target: {e}")


def delete_endpoint(sagemaker_client, endpoint_name: str):
    """Delete SageMaker endpoint."""
    try:
        sagemaker_client.delete_endpoint(EndpointName=endpoint_name)
        print(f"✓ Deleting endpoint: {endpoint_name}")

        # Wait for deletion
        waiter = sagemaker_client.get_waiter("endpoint_deleted")
        waiter.wait(
            EndpointName=endpoint_name,
            WaiterConfig={
                "Delay": 30,
                "MaxAttempts": 60,
            },
        )
        print(f"✓ Endpoint deleted: {endpoint_name}")

    except ClientError as e:
        if e.response["Error"]["Code"] == "ValidationException":
            if "Could not find endpoint" in str(e):
                print(f"✓ Endpoint does not exist: {endpoint_name}")
            else:
                raise
        else:
            raise


def delete_endpoint_config(sagemaker_client, config_name: str):
    """Delete SageMaker endpoint configuration."""
    try:
        sagemaker_client.delete_endpoint_config(EndpointConfigName=config_name)
        print(f"✓ Deleted endpoint config: {config_name}")
    except ClientError as e:
        if e.response["Error"]["Code"] == "ValidationException":
            if "Could not find endpoint configuration" in str(e):
                print(f"✓ Endpoint config does not exist: {config_name}")
            else:
                raise
        else:
            raise


def delete_model(sagemaker_client, model_name: str):
    """Delete SageMaker model."""
    try:
        sagemaker_client.delete_model(ModelName=model_name)
        print(f"✓ Deleted model: {model_name}")
    except ClientError as e:
        if e.response["Error"]["Code"] == "ValidationException":
            if "Could not find model" in str(e):
                print(f"✓ Model does not exist: {model_name}")
            else:
                raise
        else:
            raise


def delete_ecr_repository(ecr_client, repo_name: str):
    """Delete ECR repository and all images."""
    try:
        ecr_client.delete_repository(repositoryName=repo_name, force=True)
        print(f"✓ Deleted ECR repository: {repo_name}")
    except ClientError as e:
        if e.response["Error"]["Code"] == "RepositoryNotFoundException":
            print(f"✓ ECR repository does not exist: {repo_name}")
        else:
            raise


def main():
    parser = argparse.ArgumentParser(
        description="Clean up Vision Inference SageMaker resources"
    )
    parser.add_argument(
        "--endpoint-name",
        required=True,
        help="SageMaker endpoint name to delete",
    )
    parser.add_argument(
        "--delete-ecr",
        action="store_true",
        help="Also delete ECR repository",
    )
    parser.add_argument(
        "--ecr-repo",
        default="insurance-claims-vision",
        help="ECR repository name (if --delete-ecr is set)",
    )
    parser.add_argument(
        "--region",
        default="us-east-1",
        help="AWS region",
    )

    args = parser.parse_args()

    try:
        print("=== Cleaning up SageMaker Resources ===")
        print(f"Endpoint: {args.endpoint_name}")
        print(f"Region: {args.region}")

        # Initialize clients
        sagemaker_client = boto3.client("sagemaker", region_name=args.region)
        ecr_client = boto3.client("ecr", region_name=args.region)

        # Deregister autoscaling
        print("\n=== Auto Scaling ===")
        deregister_autoscaling(args.endpoint_name, args.region)

        # Delete endpoint
        print("\n=== Endpoint ===")
        delete_endpoint(sagemaker_client, args.endpoint_name)

        # Delete endpoint config
        print("\n=== Endpoint Config ===")
        config_name = f"{args.endpoint_name}-config"
        delete_endpoint_config(sagemaker_client, config_name)

        # Delete model
        print("\n=== Model ===")
        model_name = f"{args.endpoint_name}-model"
        delete_model(sagemaker_client, model_name)

        # Optionally delete ECR repository
        if args.delete_ecr:
            print("\n=== ECR Repository ===")
            delete_ecr_repository(ecr_client, args.ecr_repo)

        print("\n" + "=" * 60)
        print("✓ Cleanup Complete!")
        print("=" * 60)

    except ClientError as e:
        print(f"\n✗ AWS API error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
