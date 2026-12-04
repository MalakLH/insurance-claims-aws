import os

from aws_cdk import (
    App,
    BootstraplessSynthesizer,
    Environment,
)

from infra.stacks.foundation_stack import FoundationStack


def main() -> None:
    account_id = os.environ.get("CDK_DEFAULT_ACCOUNT")

    region = os.environ.get(
        "AWS_DEFAULT_REGION",
        "us-east-1",
    )

    if not account_id:
        raise RuntimeError("CDK_DEFAULT_ACCOUNT must be configured")

    if region not in {"us-east-1", "us-west-2"}:
        raise ValueError(f"Unsupported Learner Lab region: {region}")

    lab_role_arn = f"arn:aws:iam::{account_id}:role/LabRole"

    app = App()

    FoundationStack(
        app,
        "InsuranceClaimsFoundation",
        lab_role_arn=lab_role_arn,
        env=Environment(
            account=account_id,
            region=region,
        ),
        synthesizer=BootstraplessSynthesizer(),
        description=(
            "Foundation infrastructure for the insurance claims automation pipeline"
        ),
    )

    app.synth()


if __name__ == "__main__":
    main()
