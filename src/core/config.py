from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    project_name: str = "insurance-claims"
    environment: Literal["dev", "test", "prod"] = "dev"

    log_level: Literal[
        "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    ] = "INFO"

    # AWS
    aws_profile: str | None = None

    aws_default_region: Literal[
        "us-east-1", "us-west-2"
    ] = "us-east-1"

    # Storage
    claims_bucket: str = ""
    claims_table: str = ""

    # Machine learning
    vision_endpoint_name: str = ""

    # Orchestration
    claims_state_machine_arn: str = ""

    # API
    api_base_url: str = ""

    # Local generative AI
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:4b"

    ollama_timeout_seconds: int = Field(
        default=120,
        gt=0,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()