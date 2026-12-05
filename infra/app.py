import os

from aws_cdk import (
    App,
    BootstraplessSynthesizer,
    Environment,
)

from infra.stacks.compute_stack import ComputeStack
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

    compute_variables = (
        "CLAIMS_BUCKET",
        "CLAIMS_TABLE",
        "DOCUMENT_CODE_KEY",
        "DOCUMENT_CODE_VERSION",
    )

    compute_config = {name: os.environ.get(name, "") for name in compute_variables}

    if all(compute_config.values()):
        ComputeStack(
            app,
            "InsuranceClaimsCompute",
            lab_role_arn=lab_role_arn,
            claims_bucket=compute_config["CLAIMS_BUCKET"],
            claims_table=compute_config["CLAIMS_TABLE"],
            document_code_key=compute_config["DOCUMENT_CODE_KEY"],
            document_code_version=compute_config["DOCUMENT_CODE_VERSION"],
            env=Environment(
                account=account_id,
                region=region,
            ),
            synthesizer=BootstraplessSynthesizer(),
            description=("Compute infrastructure for insurance claim processing"),
        )

    elif any(compute_config.values()):
        missing = [name for name, value in compute_config.items() if not value]

        raise RuntimeError(
            f"Incomplete compute configuration. Missing: {', '.join(missing)}"
        )

    app.synth()


if __name__ == "__main__":
    main()
