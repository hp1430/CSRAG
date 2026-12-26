import asyncio

from temporalio.worker import Worker

from app.config.settings import Settings
from app.temporal.activities import (
    chunk_pdf_sections,
    parse_pdf,
    upsert_chunks,
    validate_pdf,
)
from app.temporal.client import create_temporal_client
from app.temporal.workflows import PdfParsingWorkflow


async def run_worker(settings: Settings | None = None) -> None:
    """Connect to Temporal and run the PDF parsing worker."""
    cfg = settings or Settings()
    client = await create_temporal_client(cfg)
    worker = Worker(
        client,
        task_queue=cfg.temporal_task_queue,
        workflows=[PdfParsingWorkflow],
        activities=[validate_pdf, parse_pdf, chunk_pdf_sections, upsert_chunks],
    )
    await worker.run()


if __name__ == "__main__":
    asyncio.run(run_worker())
