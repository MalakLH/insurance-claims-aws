import pytest
from pydantic import ValidationError

from src.core.config import Settings, get_settings


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch):
    for field_name in Settings.model_fields:
        monkeypatch.delenv(
            field_name.upper(),
            raising=False,
        )
        monkeypatch.delenv(
            field_name.lower(),
            raising=False,
        )

    get_settings.cache_clear()

    yield

    get_settings.cache_clear()


def test_default_settings():
    settings = Settings(_env_file=None)

    assert settings.project_name == "insurance-claims"
    assert settings.environment == "dev"
    assert settings.aws_default_region == "us-east-1"
    assert settings.log_level == "INFO"


def test_default_settings_do_not_require_aws():
    settings = Settings(_env_file=None)

    assert settings.aws_profile is None
    assert settings.claims_bucket == ""
    assert settings.claims_table == ""


def test_default_ollama_configuration():
    settings = Settings(_env_file=None)

    assert settings.ollama_model == "qwen3:4b"
    assert settings.ollama_timeout_seconds == 120


def test_environment_variable_override(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("CLAIMS_BUCKET", "test-bucket")

    settings = Settings(_env_file=None)

    assert settings.environment == "test"
    assert settings.log_level == "DEBUG"
    assert settings.claims_bucket == "test-bucket"


@pytest.mark.parametrize(
    "region",
    ["us-east-1", "us-west-2"],
)
def test_supported_aws_regions(region):
    settings = Settings(
        _env_file=None,
        aws_default_region=region,
    )

    assert settings.aws_default_region == region


def test_unsupported_aws_region():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            aws_default_region="eu-west-3",
        )


def test_invalid_environment():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            environment="invalid",
        )


def test_invalid_log_level():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            log_level="INVALID",
        )


@pytest.mark.parametrize("timeout", [0, -1])
def test_invalid_ollama_timeout(timeout):
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            ollama_timeout_seconds=timeout,
        )


def test_env_file_loading(tmp_path):
    env_file = tmp_path / ".env"

    env_file.write_text(
        "ENVIRONMENT=test\nCLAIMS_BUCKET=example-bucket\nOLLAMA_TIMEOUT_SECONDS=60\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.environment == "test"
    assert settings.claims_bucket == "example-bucket"
    assert settings.ollama_timeout_seconds == 60


def test_environment_overrides_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"

    env_file.write_text(
        "LOG_LEVEL=INFO\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    settings = Settings(_env_file=env_file)

    assert settings.log_level == "DEBUG"


def test_settings_are_cached(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    first = get_settings()
    second = get_settings()

    assert first is second
