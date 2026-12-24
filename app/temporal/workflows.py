from datetime import timedelta

from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    from app.schemas.pdf import ParsedPDF
    from app.temporal.activities import parse_pdf, validate_pdf


@workflow.defn
class PdfParsingWorkflow:
    """Workflow that validates a PDF and then parses it with Docling."""

    @workflow.run
    async def run(
        self,
        pdf_path: str,
        max_pages: int = 50,
        max_file_size_mb: int = 50,
        do_ocr: bool = False,
    ) -> ParsedPDF:
        validated_path = await workflow.execute_activity(
            validate_pdf,
            args=[pdf_path, max_pages, max_file_size_mb],
            start_to_close_timeout=timedelta(seconds=30),
        )
        return await workflow.execute_activity(
            parse_pdf,
            args=[validated_path, max_pages, max_file_size_mb, do_ocr],
            start_to_close_timeout=timedelta(minutes=5),
        )
