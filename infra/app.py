import os

from aws_cdk import (
    App,
    BootstraplessSynthesizer,
    Environment,
)

from infra.stacks.api_stack import ApiStack
from infra.stacks.compute_stack import ComputeStack
from infra.stacks.foundation_stack import FoundationStack
from infra.stacks.ingestion_stack import IngestionStack
from infra.stacks.orchestration_stack import (
    OrchestrationStack,
)


def main() -> None:
    account_id = os.environ.get(
        "CDK_DEFAULT_ACCOUNT",
        "",
    )

    if not account_id:
        raise RuntimeError("CDK_DEFAULT_ACCOUNT is required")

    region = os.environ.get(
        "AWS_DEFAULT_REGION",
        "us-east-1",
    )

    if region not in {"us-east-1", "us-west-2"}:
        raise RuntimeError(f"Unsupported Learner Lab region: {region}")

    lab_role_arn = f"arn:aws:iam::{account_id}:role/LabRole"

    environment = Environment(
        account=account_id,
        region=region,
    )

    app = App()

    # --------------------------------------------------
    # 1. Foundation infrastructure
    # --------------------------------------------------

    FoundationStack(
        app,
        "InsuranceClaimsFoundation",
        lab_role_arn=lab_role_arn,
        env=environment,
        synthesizer=BootstraplessSynthesizer(),
        description=("Foundation infrastructure for insurance claims automation"),
    )

    # --------------------------------------------------
    # 2. Retrieve compute configuration
    # --------------------------------------------------

    compute_variables = (
        "CLAIMS_BUCKET",
        "CLAIMS_TABLE",
        "DOCUMENT_CODE_KEY",
        "DOCUMENT_CODE_VERSION",
    )

    compute_config = {name: os.environ.get(name, "") for name in compute_variables}

    artifact_configured = any(
        compute_config[name]
        for name in (
            "DOCUMENT_CODE_KEY",
            "DOCUMENT_CODE_VERSION",
        )
    )

    # Foundation-only environments are supported.
    # Once artifact configuration is provided, all
    # compute variables become mandatory.

    if artifact_configured:
        missing = [name for name, value in compute_config.items() if not value]

        if missing:
            raise RuntimeError(
                f"Incomplete compute configuration. Missing: {', '.join(missing)}"
            )

        # ----------------------------------------------
        # 3. Compute infrastructure
        # ----------------------------------------------

        compute_stack = ComputeStack(
            app,
            "InsuranceClaimsCompute",
            lab_role_arn=lab_role_arn,
            claims_bucket=compute_config["CLAIMS_BUCKET"],
            claims_table=compute_config["CLAIMS_TABLE"],
            document_code_key=compute_config["DOCUMENT_CODE_KEY"],
            document_code_version=compute_config["DOCUMENT_CODE_VERSION"],
            env=environment,
            synthesizer=BootstraplessSynthesizer(),
            description=("Compute infrastructure for insurance claim processing"),
        )

        # Construct the ARN using the existing Lambda
        # function's explicitly configured name.

        document_lambda_arn = (
            f"arn:aws:lambda:{region}:{account_id}:"
            "function:insurance-claims-document-processor"
        )


        # ----------------------------------------------
        # 4. Orchestration infrastructure
        # ----------------------------------------------

        workflow_config = {
            name: os.environ.get(name, "")
            for name in (
                "VISION_LAMBDA_ARN",
                "SCORING_LAMBDA_ARN",
                "FINALIZATION_LAMBDA_ARN",
            )
        }

        orchestration_stack = OrchestrationStack(
            app,
            "InsuranceClaimsOrchestration",
            lab_role_arn=lab_role_arn,
            document_lambda_arn=document_lambda_arn,
            vision_lambda_arn=(
                workflow_config["VISION_LAMBDA_ARN"]
                or None
            ),
            scoring_lambda_arn=(
                workflow_config["SCORING_LAMBDA_ARN"]
                or None
            ),
            finalization_lambda_arn=(
                workflow_config["FINALIZATION_LAMBDA_ARN"]
                or None
            ),
            env=environment,
            synthesizer=BootstraplessSynthesizer(),
            description=(
                "Step Functions orchestration "
                "for insurance claim processing"
            ),
        )

        orchestration_stack.add_stack_dependency(compute_stack)


        # ----------------------------------------------
        # 5. Ingestion infrastructure
        # ----------------------------------------------

        ingestion_config = {
            name: os.environ.get(name, "")
            for name in (
                "INGESTION_CODE_KEY",
                "INGESTION_CODE_VERSION",
            )
        }

        if any(ingestion_config.values()):
            missing = [name for name, value in ingestion_config.items() if not value]

            if missing:
                raise RuntimeError(
                    f"Incomplete ingestion configuration. Missing: {', '.join(missing)}"
                )

            state_machine_arn = (
                f"arn:aws:states:{region}:{account_id}:"
                "stateMachine:insurance-claims-document-workflow"
            )

            ingestion_stack = IngestionStack(
                app,
                "InsuranceClaimsIngestion",
                lab_role_arn=lab_role_arn,
                claims_bucket=compute_config["CLAIMS_BUCKET"],
                claims_table=compute_config["CLAIMS_TABLE"],
                state_machine_arn=state_machine_arn,
                ingestion_code_key=ingestion_config["INGESTION_CODE_KEY"],
                ingestion_code_version=ingestion_config["INGESTION_CODE_VERSION"],
                env=environment,
                synthesizer=BootstraplessSynthesizer(),
                description="Event-driven insurance claim ingestion",
            )

            ingestion_stack.add_stack_dependency(orchestration_stack)

            # ------------------------------------------
            # 6. Submission API infrastructure
            # ------------------------------------------

            submission_config = {
                name: os.environ.get(name, "")
                for name in (
                    "SUBMISSION_CODE_KEY",
                    "SUBMISSION_CODE_VERSION",
                )
            }

            if any(submission_config.values()):
                missing = [
                    name for name, value in submission_config.items() if not value
                ]

                if missing:
                    raise RuntimeError(
                        "Incomplete submission configuration. "
                        f"Missing: {', '.join(missing)}"
                    )

                api_stack = ApiStack(
                    app,
                    "InsuranceClaimsApi",
                    lab_role_arn=lab_role_arn,
                    claims_bucket=compute_config["CLAIMS_BUCKET"],
                    claims_table=compute_config["CLAIMS_TABLE"],
                    submission_code_key=submission_config["SUBMISSION_CODE_KEY"],
                    submission_code_version=submission_config[
                        "SUBMISSION_CODE_VERSION"
                    ],
                    env=environment,
                    synthesizer=BootstraplessSynthesizer(),
                    description="Insurance claims submission HTTP API",
                )

                api_stack.add_stack_dependency(ingestion_stack)

    app.synth()


if __name__ == "__main__":
    main()
