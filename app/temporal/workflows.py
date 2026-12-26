from datetime import timedelta

from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    from app.temporal.activities import (
        chunk_pdf_sections,
        parse_pdf,
        upsert_chunks,
        validate_pdf,
    )


@workflow.defn
class PdfParsingWorkflow:
    """Workflow that validates, parses, chunks, and upserts a PDF into Qdrant."""

    @workflow.run
    async def run(
        self,
        pdf_path: str,
        document_id: str,
        max_pages: int = 50,
        max_file_size_mb: int = 50,
        do_ocr: bool = False,
        chunk_size: int | None = None,
        overlap: int | None = None,
    ) -> dict:
        validated_path = await workflow.execute_activity(
            validate_pdf,
            args=[pdf_path, max_pages, max_file_size_mb],
            start_to_close_timeout=timedelta(seconds=30),
        )
        parsed = await workflow.execute_activity(
            parse_pdf,
            args=[validated_path, max_pages, max_file_size_mb, do_ocr],
            start_to_close_timeout=timedelta(minutes=5),
        )
        chunks = await workflow.execute_activity(
            chunk_pdf_sections,
            args=[parsed, chunk_size, overlap],
            start_to_close_timeout=timedelta(minutes=2),
        )
        point_ids = await workflow.execute_activity(
            upsert_chunks,
            args=[document_id, chunks],
            start_to_close_timeout=timedelta(minutes=2),
        )
        return {
            "document_id": document_id,
            "point_ids": point_ids,
            "chunk_count": len(point_ids),
        }
