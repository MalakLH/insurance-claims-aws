
import json

import pytest

from workflows.claims_workflow import (
    build_claims_workflow,
)

DOCUMENT_ARN = (
    "arn:aws:lambda:us-east-1:123456789012:"
    "function:document"
)

VISION_ARN = (
    "arn:aws:lambda:us-east-1:123456789012:"
    "function:vision"
)

SCORING_ARN = (
    "arn:aws:lambda:us-east-1:123456789012:"
    "function:scoring"
)

FINALIZATION_ARN = (
    "arn:aws:lambda:us-east-1:123456789012:"
    "function:finalization"
)


@pytest.fixture
def definition():
    return build_claims_workflow(
        document_lambda_arn=DOCUMENT_ARN,
        vision_lambda_arn=VISION_ARN,
        scoring_lambda_arn=SCORING_ARN,
        finalization_lambda_arn=FINALIZATION_ARN,
    )


def validate_transitions(definition):
    states = definition["States"]

    assert definition["StartAt"] in states

    for state in states.values():
        if "Next" in state:
            assert state["Next"] in states

        if "Default" in state:
            assert state["Default"] in states

        for choice in state.get("Choices", []):
            assert choice["Next"] in states

        for catcher in state.get("Catch", []):
            assert catcher["Next"] in states

        for branch in state.get("Branches", []):
            validate_transitions(branch)


def test_all_transitions_are_valid(definition):
    validate_transitions(definition)


def test_definition_is_json_serializable(definition):
    assert json.loads(json.dumps(definition)) == definition


def test_processing_initialized_first(definition):
    assert definition["StartAt"] == "MarkClaimProcessing"

    state = definition["States"]["MarkClaimProcessing"]

    assert state["Resource"] == FINALIZATION_ARN
    assert state["Parameters"]["action"] == "start_processing"

    assert state["Parameters"]["execution_arn.$"] == (
        "$$.Execution.Id"
    )

    assert state["Next"] == "ProcessEvidence"


def test_parallel_evidence_processing(definition):
    parallel = definition["States"]["ProcessEvidence"]

    assert parallel["Type"] == "Parallel"
    assert len(parallel["Branches"]) == 2

    document, vision = parallel["Branches"]

    assert document["StartAt"] == "StartDocumentAnalysis"
    assert vision["StartAt"] == "StartVisionInference"

    assert document["States"]["StartDocumentAnalysis"][
        "Resource"
    ] == DOCUMENT_ARN

    assert vision["States"]["StartVisionInference"][
        "Resource"
    ] == VISION_ARN

    assert parallel["Next"] == "ScoreClaim"


def test_manifest_is_source_of_evidence(definition):
    document, vision = definition["States"][
        "ProcessEvidence"
    ]["Branches"]

    assert document["States"]["StartDocumentAnalysis"][
        "Parameters"
    ]["document.$"] == "$.processing.document"

    assert vision["States"]["StartVisionInference"][
        "Parameters"
    ]["images.$"] == "$.processing.images"



def test_polling_is_bounded(definition):
    branches = definition["States"][
        "ProcessEvidence"
    ]["Branches"]

    for prefix, branch in zip(
        ("Document", "Vision"),
        branches,
        strict=True,
    ):
        states = branch["States"]

        check_state = f"{prefix}CheckPollLimit"
        exceeded_state = f"{prefix}PollingLimitExceeded"

        limit = states[check_state]["Choices"][0]

        assert limit["NumericGreaterThanEquals"] == 150

        assert limit["Next"] == exceeded_state

        assert states[exceeded_state]["Type"] == "Fail"



def test_scoring_receives_both_results(definition):
    state = definition["States"]["ScoreClaim"]

    assert state["Resource"] == SCORING_ARN

    parameters = state["Parameters"]

    assert parameters["action"] == "score"

    assert parameters["document_reference.$"] == (
        "$.evidence[0].result_reference"
    )

    assert parameters["vision_reference.$"] == (
        "$.evidence[1].result_reference"
    )

    assert parameters["images.$"] == "$.processing.images"

    assert state["Next"] == "FinalizeClaim"


def test_finalization_receives_all_results(definition):
    state = definition["States"]["FinalizeClaim"]

    assert state["Resource"] == FINALIZATION_ARN

    parameters = state["Parameters"]

    assert parameters["action"] == "finalize"

    assert parameters["scoring_reference.$"] == (
        "$.scoring.result_reference"
    )

    assert parameters["execution_arn.$"] == (
        "$$.Execution.Id"
    )


def test_technical_failures_are_recorded(definition):
    states = definition["States"]

    for name in (
        "ProcessEvidence",
        "ScoreClaim",
        "FinalizeClaim",
    ):
        catcher = states[name]["Catch"][0]

        assert catcher["ErrorEquals"] == ["States.ALL"]

        assert catcher["Next"] == "RecordWorkflowFailure"

    failure = states["RecordWorkflowFailure"]

    assert failure["Parameters"]["action"] == "fail"

    assert failure["Parameters"]["error_code.$"] == (
        "$.error.Error"
    )

    assert states["ClaimProcessingFailed"]["Type"] == "Fail"


def test_no_automatic_retry_for_vision_submission(
    definition,
):
    vision = definition["States"][
        "ProcessEvidence"
    ]["Branches"][1]

    assert "Retry" not in vision["States"][
        "StartVisionInference"
    ]


def test_no_automatic_retry_for_scoring(definition):
    assert "Retry" not in definition["States"]["ScoreClaim"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"document_lambda_arn": ""},
        {"vision_lambda_arn": ""},
        {"scoring_lambda_arn": ""},
        {"finalization_lambda_arn": ""},
        {"poll_interval_seconds": 0},
        {"max_polls": 0},
        {"workflow_timeout_seconds": 100},
    ],
)
def test_invalid_configuration(overrides):
    arguments = {
        "document_lambda_arn": DOCUMENT_ARN,
        "vision_lambda_arn": VISION_ARN,
        "scoring_lambda_arn": SCORING_ARN,
        "finalization_lambda_arn": FINALIZATION_ARN,
    }

    arguments.update(overrides)

    with pytest.raises(ValueError):
        build_claims_workflow(**arguments)

def collect_state_names(definition):
    names = []

    for name, state in definition["States"].items():
        names.append(name)

        for branch in state.get("Branches", []):
            names.extend(collect_state_names(branch))

    return names


def test_state_names_are_globally_unique(definition):
    names = collect_state_names(definition)

    duplicates = {
        name
        for name in names
        if names.count(name) > 1
    }

    assert not duplicates, (
        f"Duplicate state names: {sorted(duplicates)}"
    )
