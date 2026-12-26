from pathlib import Path
from uuid import UUID, uuid4

from langchain_core.documents import Document

from app.config.settings import Settings
from app.parsing.pdf_parser import PdfParser
from app.parsing.section_chunker import SectionChunker
from app.repositories.vector_repository import VectorRepositoryClient
from app.temporal.client import create_temporal_client
from app.temporal.workflows import PdfParsingWorkflow


# def add_pdf(
#     pdf_path: str | Path,
#     *,
#     document_id: UUID | None = None,
#     parser: PdfParser | None = None,
#     chunker: SectionChunker | None = None,
#     vector_repo: VectorRepositoryClient | None = None,
# ) -> tuple[UUID, list[str]]:
#     """Parse a PDF, chunk its sections, and upsert the chunks into Qdrant."""
#     doc_id = document_id or uuid4()
#     pdf_parser = parser or PdfParser.from_settings()
#     section_chunker = chunker or SectionChunker.from_settings()
#     repo = vector_repo or VectorRepositoryClient.from_settings()
#
#     parsed = pdf_parser.parse(pdf_path)
#     chunks = section_chunker.chunk_sections(parsed.sections, source=parsed.source)
#     point_ids = repo.upsert(doc_id, chunks)
#     return doc_id, point_ids


async def add_pdf(
    pdf_path: str | Path,
    *,
    document_id: UUID | None = None,
    settings: Settings | None = None,
) -> tuple[UUID, list[str]]:
    """Run PdfParsingWorkflow via Temporal to validate, parse, chunk, and upsert a PDF."""
    cfg = settings or Settings()
    doc_id = document_id or uuid4()
    client = await create_temporal_client(cfg)
    result = await client.execute_workflow(
        PdfParsingWorkflow.run,
        args=[
            str(pdf_path),
            str(doc_id),
            cfg.csrag_pdf_max_pages,
            cfg.csrag_pdf_max_file_size_mb,
            cfg.csrag_pdf_do_ocr,
            cfg.csrag_chunk_size_words,
            cfg.csrag_chunk_overlap_words,
        ],
        id=f"pdf-ingest-{doc_id}",
        task_queue=cfg.temporal_task_queue,
    )
    return doc_id, result["point_ids"]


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
