from unittest.mock import patch

import pytest

from src.core.aws import (
    AWS_CLIENT_CONFIG,
    clear_aws_cache,
    get_aws_client,
    get_aws_session,
)
from src.core.config import Settings


@pytest.fixture(autouse=True)
def reset_aws_cache():
    clear_aws_cache()
    yield
    clear_aws_cache()


def test_session_with_profile():
    settings = Settings(
        aws_profile="learner-lab",
        aws_default_region="us-east-1",
    )

    with (
        patch(
            "src.core.aws.get_settings",
            return_value=settings,
        ),
        patch("src.core.aws.boto3.Session") as session,
    ):
        get_aws_session()

        session.assert_called_once_with(
            profile_name="learner-lab",
            region_name="us-east-1",
        )


def test_session_without_profile():
    settings = Settings(
        aws_profile=None,
        aws_default_region="us-east-1",
    )

    with (
        patch(
            "src.core.aws.get_settings",
            return_value=settings,
        ),
        patch("src.core.aws.boto3.Session") as session,
    ):
        get_aws_session()

        session.assert_called_once_with(
            region_name="us-east-1",
        )


def test_session_uses_configured_region():
    settings = Settings(
        aws_profile=None,
        aws_default_region="us-west-2",
    )

    with (
        patch(
            "src.core.aws.get_settings",
            return_value=settings,
        ),
        patch("src.core.aws.boto3.Session") as session,
    ):
        get_aws_session()

        session.assert_called_once_with(
            region_name="us-west-2",
        )


def test_session_is_cached():
    with patch("src.core.aws.boto3.Session") as session:
        first = get_aws_session()
        second = get_aws_session()

        assert first is second
        session.assert_called_once()


def test_client_creation():
    with patch("src.core.aws.get_aws_session") as session:
        get_aws_client("s3")

        session.return_value.client.assert_called_once_with(
            "s3",
            config=AWS_CLIENT_CONFIG,
        )


def test_client_is_cached():
    with patch("src.core.aws.get_aws_session") as session:
        first = get_aws_client("s3")
        second = get_aws_client("s3")

        assert first is second
        session.return_value.client.assert_called_once()


def test_different_services_create_different_clients():
    with patch("src.core.aws.get_aws_session") as session:
        session.return_value.client.side_effect = lambda service_name, **kwargs: (
            object()
        )

        s3 = get_aws_client("s3")
        textract = get_aws_client("textract")

        assert s3 is not textract
        assert session.return_value.client.call_count == 2


@pytest.mark.parametrize("service_name", ["", " ", "   "])
def test_empty_service_name_rejected(service_name):
    with pytest.raises(ValueError, match="cannot be empty"):
        get_aws_client(service_name)


def test_clear_cache_recreates_session():
    with patch("src.core.aws.boto3.Session") as session:
        session.side_effect = [object(), object()]

        first = get_aws_session()

        clear_aws_cache()

        second = get_aws_session()

        assert first is not second
        assert session.call_count == 2


def test_clear_cache_recreates_client():
    with patch("src.core.aws.get_aws_session") as session:
        session.return_value.client.side_effect = [
            object(),
            object(),
        ]

        first = get_aws_client("s3")

        clear_aws_cache()

        second = get_aws_client("s3")

        assert first is not second


def test_client_timeout_configuration():
    assert AWS_CLIENT_CONFIG.connect_timeout == 10
    assert AWS_CLIENT_CONFIG.read_timeout == 60


def test_client_retry_configuration():
    assert AWS_CLIENT_CONFIG.retries["mode"] == "standard"
    assert AWS_CLIENT_CONFIG.retries["total_max_attempts"] == 4
