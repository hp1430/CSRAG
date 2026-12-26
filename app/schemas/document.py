from uuid import UUID

from pydantic import BaseModel, Field


class AddDocumentRequest(BaseModel):
    pdf_path: str = Field(..., description="Path to the PDF file to ingest.")
    document_id: UUID | None = Field(
        default=None,
        description="Optional UUID for the document; generated automatically if omitted.",
    )


class AddDocumentResponse(BaseModel):
    document_id: UUID
    point_ids: list[str]
    chunk_count: int


class SearchChunkResponse(BaseModel):
    page_content: str
    metadata: dict


class SearchResponse(BaseModel):
    query: str
    results: list[SearchChunkResponse]


class DeleteDocumentResponse(BaseModel):
    document_id: UUID
    deleted: bool
