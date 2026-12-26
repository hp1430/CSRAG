from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, status

from app.schemas.document import (
    AddDocumentRequest,
    AddDocumentResponse,
    DeleteDocumentResponse,
    SearchChunkResponse,
    SearchResponse,
)
from app.services.process_pdfs import add_pdf, delete_pdf, search_pdfs

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=AddDocumentResponse, status_code=status.HTTP_201_CREATED)
async def insert_document(payload: AddDocumentRequest) -> AddDocumentResponse:
    try:
        doc_id, point_ids = await add_pdf(payload.pdf_path, document_id=payload.document_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return AddDocumentResponse(
        document_id=doc_id,
        point_ids=point_ids,
        chunk_count=len(point_ids),
    )


@router.get("/search", response_model=SearchResponse)
def search_documents(
    q: str = Query(..., description="Search query text."),
    k: int | None = Query(default=None, ge=1, description="Maximum number of results to return."),
) -> SearchResponse:
    try:
        docs = search_pdfs(q, k=k)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return SearchResponse(
        query=q.strip(),
        results=[
            SearchChunkResponse(page_content=doc.page_content, metadata=doc.metadata)
            for doc in docs
        ],
    )


@router.delete("/{document_id}", response_model=DeleteDocumentResponse)
def delete_document(document_id: UUID) -> DeleteDocumentResponse:
    deleted_id = delete_pdf(document_id)
    if deleted_id is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document not found: {document_id}",
        )
    return DeleteDocumentResponse(document_id=deleted_id, deleted=True)
