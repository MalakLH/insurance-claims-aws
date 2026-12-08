from functools import lru_cache

import boto3
from botocore.config import Config

from src.core.config import get_settings

AWS_CLIENT_CONFIG = Config(
    connect_timeout=10,
    read_timeout=60,
    retries={
        "mode": "standard",
        "total_max_attempts": 4,
    },
)


@lru_cache(maxsize=1)
def get_aws_session() -> boto3.Session:
    """Create a reusable AWS session from application settings."""
    settings = get_settings()

    session_kwargs = {
        "region_name": settings.aws_default_region,
    }

    if settings.aws_profile:
        session_kwargs["profile_name"] = settings.aws_profile

    return boto3.Session(**session_kwargs)


@lru_cache(maxsize=16)
def get_aws_client(service_name: str):
    """Create and cache an AWS service client."""
    if not service_name.strip():
        raise ValueError("AWS service name cannot be empty")

    session = get_aws_session()

    return session.client(
        service_name,
        config=AWS_CLIENT_CONFIG,
    )


def clear_aws_cache() -> None:
    """Clear cached clients and sessions."""
    get_aws_client.cache_clear()
    get_aws_session.cache_clear()
