import json

import pytest
from aws_cdk import (
    App,
    BootstraplessSynthesizer,
    Environment,
)
from aws_cdk.assertions import Template

from infra.stacks.orchestration_stack import (
    OrchestrationStack,
)

ACCOUNT_ID = "123456789012"
REGION = "us-east-1"

LAB_ROLE_ARN = f"arn:aws:iam::{ACCOUNT_ID}:role/LabRole"

DOCUMENT_LAMBDA_ARN = (
    f"arn:aws:lambda:{REGION}:{ACCOUNT_ID}:function:insurance-claims-document-processor"
)

STATE_MACHINE_NAME = "insurance-claims-document-workflow"


@pytest.fixture
def template():
    app = App()

    stack = OrchestrationStack(
        app,
        "TestOrchestrationStack",
        lab_role_arn=LAB_ROLE_ARN,
        document_lambda_arn=DOCUMENT_LAMBDA_ARN,
        env=Environment(
            account=ACCOUNT_ID,
            region=REGION,
        ),
        synthesizer=BootstraplessSynthesizer(),
    )

    return Template.from_stack(stack)


@pytest.fixture
def state_machine_properties(template):
    resources = template.find_resources("AWS::StepFunctions::StateMachine")

    assert len(resources) == 1

    resource = next(iter(resources.values()))

    return resource["Properties"]


@pytest.fixture
def definition(state_machine_properties):
    return json.loads(state_machine_properties["DefinitionString"])


def test_one_state_machine_created(template):
    template.resource_count_is(
        "AWS::StepFunctions::StateMachine",
        1,
    )


def test_standard_workflow(template):
    template.has_resource_properties(
        "AWS::StepFunctions::StateMachine",
        {
            "StateMachineType": "STANDARD",
        },
    )


def test_state_machine_name(template):
    template.has_resource_properties(
        "AWS::StepFunctions::StateMachine",
        {
            "StateMachineName": STATE_MACHINE_NAME,
        },
    )


def test_existing_lab_role_reused(template):
    template.has_resource_properties(
        "AWS::StepFunctions::StateMachine",
        {
            "RoleArn": LAB_ROLE_ARN,
        },
    )


@pytest.mark.parametrize(
    "resource_type",
    [
        "AWS::IAM::Role",
        "AWS::IAM::Policy",
        "AWS::IAM::ManagedPolicy",
        "AWS::IAM::User",
    ],
)
def test_no_new_iam_resources(
    template,
    resource_type,
):
    template.resource_count_is(
        resource_type,
        0,
    )


def test_no_additional_lambda_created(template):
    template.resource_count_is(
        "AWS::Lambda::Function",
        0,
    )


def test_no_additional_s3_bucket_created(template):
    template.resource_count_is(
        "AWS::S3::Bucket",
        0,
    )


def test_no_additional_dynamodb_table_created(
    template,
):
    template.resource_count_is(
        "AWS::DynamoDB::Table",
        0,
    )


def test_definition_start_state(definition):
    assert definition["StartAt"] == "StartDocumentAnalysis"


def test_definition_timeout(definition):
    assert definition["TimeoutSeconds"] == 600


def test_definition_polling_interval(definition):
    assert definition["States"]["WaitForTextract"]["Seconds"] == 3


@pytest.mark.parametrize(
    "state_name",
    [
        "StartDocumentAnalysis",
        "PollDocumentAnalysis",
        "FinalizeDocument",
    ],
)
def test_tasks_reference_existing_lambda(
    definition,
    state_name,
):
    assert definition["States"][state_name]["Resource"] == DOCUMENT_LAMBDA_ARN


def test_execution_id_forwarded(definition):
    parameters = definition["States"]["StartDocumentAnalysis"]["Parameters"]

    assert parameters["execution_id.$"] == "$$.Execution.Id"


def test_state_machine_name_output(template):
    template.has_output(
        "DocumentStateMachineName",
        {
            "Value": STATE_MACHINE_NAME,
        },
    )


def test_state_machine_arn_output(template):
    outputs = template.to_json()["Outputs"]

    assert "DocumentStateMachineArn" in outputs

    assert outputs["DocumentStateMachineArn"]["Value"]


def test_project_tags(state_machine_properties):
    tags = {tag["Key"]: tag["Value"] for tag in state_machine_properties["Tags"]}

    assert tags["Project"] == "insurance-claims"
    assert tags["Environment"] == "dev"
    assert tags["ManagedBy"] == "CDK"
