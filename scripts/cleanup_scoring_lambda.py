"""
Cleanup script for AWS Lambda scoring function.

Deletes the Lambda function to stop charges. Optionally deletes ECR repository.
Preserves ECR images by default for faster redeployments.
"""

import argparse
import sys

import boto3
from botocore.exceptions import ClientError

DEFAULT_REGION = "us-east-1"
DEFAULT_ECR_REPO = "insurance-claims-scoring"


def delete_lambda_function(lambda_client, function_name: str) -> bool:
    """Delete Lambda function. Returns True if deleted, False if already gone."""
    try:
        lambda_client.delete_function(FunctionName=function_name)
        print(f"✓ Deleted Lambda function: {function_name}")
        return True
    except lambda_client.exceptions.ResourceNotFoundException:
        print(f"✓ Lambda function does not exist: {function_name}")
        return False
    except ClientError as e:
        print(f"✗ Failed to delete Lambda function: {e}")
        return False


def delete_ecr_repository(ecr_client, repo_name: str) -> bool:
    """Delete ECR repository and all images. Returns True if deleted."""
    try:
        ecr_client.delete_repository(repositoryName=repo_name, force=True)
        print(f"✓ Deleted ECR repository: {repo_name}")
        return True
    except ecr_client.exceptions.RepositoryNotFoundException:
        print(f"✓ ECR repository does not exist: {repo_name}")
        return False
    except ClientError as e:
        print(f"✗ Failed to delete ECR repository: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Cleanup AWS Lambda scoring function"
    )
    parser.add_argument(
        "--function-name",
        required=True,
        help="Lambda function name to delete",
    )
    parser.add_argument(
        "--delete-ecr",
        action="store_true",
        help="Also delete ECR repository and images",
    )
    parser.add_argument(
        "--ecr-repo",
        default=DEFAULT_ECR_REPO,
        help="ECR repository name (only used with --delete-ecr)",
    )
    parser.add_argument("--region", default=DEFAULT_REGION, help="AWS region")

    args = parser.parse_args()

    # Initialize AWS clients
    lambda_client = boto3.client("lambda", region_name=args.region)
    ecr_client = boto3.client("ecr", region_name=args.region)

    print(f"=== Cleaning up AWS Lambda Resources ===")
    print(f"Function: {args.function_name}")
    print(f"Region: {args.region}")

    # Delete Lambda function
    print(f"\n=== Lambda Function ===")
    delete_lambda_function(lambda_client, args.function_name)

    # Optionally delete ECR repository
    if args.delete_ecr:
        print(f"\n=== ECR Repository ===")
        delete_ecr_repository(ecr_client, args.ecr_repo)
    else:
        print(f"\n=== ECR Repository ===")
        print(
            f"✓ Preserved ECR repository: {args.ecr_repo} (use --delete-ecr to remove)"
        )

    print(f"\n{'=' * 60}")
    print(f"✓ Cleanup Complete!")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
