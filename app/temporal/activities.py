from uuid import UUID

from langchain_core.documents import Document
from temporalio import activity

from app.parsing.pdf_parser import PdfParser
from app.parsing.section_chunker import SectionChunker
from app.repositories.vector_repository import VectorRepositoryClient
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


@activity.defn
async def chunk_pdf_sections(
    parsed_pdf: ParsedPDF,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[dict]:
    """Chunk ParsedPDF sections using SectionChunker and return serializable dicts."""
    if chunk_size is not None and overlap is not None:
        chunker = SectionChunker(chunk_size=chunk_size, overlap=overlap)
    else:
        chunker = SectionChunker.from_settings()
    docs = chunker.chunk_sections(parsed_pdf.sections, source=parsed_pdf.source)
    return [
        {"page_content": doc.page_content, "metadata": doc.metadata}
        for doc in docs
    ]


@activity.defn
async def upsert_chunks(
    document_id: str,
    chunks: list[dict],
) -> list[str]:
    """Upsert serialized chunk dicts into Qdrant and return the point IDs."""
    docs = [
        Document(
            page_content=chunk["page_content"],
            metadata=chunk.get("metadata", {}),
        )
        for chunk in chunks
    ]
    repo = VectorRepositoryClient.from_settings()
    return repo.upsert(UUID(document_id), docs)
