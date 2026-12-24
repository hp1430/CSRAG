from temporalio.client import Client
from temporalio.contrib.pydantic import pydantic_data_converter

from app.config.settings import Settings


async def create_temporal_client(settings: Settings | None = None) -> Client:
    """Create and return a Temporal client using application settings."""
    cfg = settings or Settings()
    return await Client.connect(
        cfg.temporal_host,
        namespace=cfg.temporal_namespace,
        data_converter=pydantic_data_converter,
    )
