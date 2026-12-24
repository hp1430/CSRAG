from temporalio import activity

from app.parsing.pdf_parser import PdfParser
from app.schemas.pdf import ParsedPDF


@activity.defn
async def validate_pdf(
    pdf_path: str,
    max_pages: int = 50,
    max_file_size_mb: int = 50,
) -> str:
    """Validate a PDF file before parsing and return its path string."""
    parser = PdfParser(
        max_pages=max_pages,
        max_file_size_mb=max_file_size_mb,
        do_ocr=False,
        converter=None,
    )
    return str(parser.validate(pdf_path))


@activity.defn
async def parse_pdf(
    pdf_path: str,
    max_pages: int = 50,
    max_file_size_mb: int = 50,
    do_ocr: bool = False,
) -> ParsedPDF:
    """Validate and parse a PDF file with Docling, returning a ParsedPDF."""
    parser = PdfParser(
        max_pages=max_pages,
        max_file_size_mb=max_file_size_mb,
        do_ocr=do_ocr,
        converter=None,
    )
    return parser.parse(pdf_path)
