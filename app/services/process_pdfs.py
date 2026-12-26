from pathlib import Path
from uuid import UUID, uuid4

from langchain_core.documents import Document

from app.parsing.pdf_parser import PdfParser
from app.parsing.section_chunker import SectionChunker
from app.repositories.vector_repository import VectorRepositoryClient


def add_pdf(
    pdf_path: str | Path,
    *,
    document_id: UUID | None = None,
    parser: PdfParser | None = None,
    chunker: SectionChunker | None = None,
    vector_repo: VectorRepositoryClient | None = None,
) -> tuple[UUID, list[str]]:
    """Parse a PDF, chunk its sections, and upsert the chunks into Qdrant."""
    doc_id = document_id or uuid4()
    pdf_parser = parser or PdfParser.from_settings()
    section_chunker = chunker or SectionChunker.from_settings()
    repo = vector_repo or VectorRepositoryClient.from_settings()

    parsed = pdf_parser.parse(pdf_path)
    chunks = section_chunker.chunk_sections(parsed.sections, source=parsed.source)
    point_ids = repo.upsert(doc_id, chunks)
    return doc_id, point_ids


def search_pdfs(
    query: str,
    *,
    k: int | None = None,
    vector_repo: VectorRepositoryClient | None = None,
) -> list[Document]:
    """Validate a search query and return similar chunks from Qdrant."""
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("query must not be empty")

    repo = vector_repo or VectorRepositoryClient.from_settings()
    return repo.search(cleaned_query, k=k)


def delete_pdf(
    document_id: UUID,
    *,
    vector_repo: VectorRepositoryClient | None = None,
) -> UUID | None:
    """Delete all chunks for document_id from Qdrant; return id if found else None."""
    repo = vector_repo or VectorRepositoryClient.from_settings()
    return repo.delete(document_id)
