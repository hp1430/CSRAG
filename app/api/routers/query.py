from functools import lru_cache

from fastapi import APIRouter, Depends

from app.api.controllers.query_controller import handle_query
from app.schemas.query import QueryRequest, QueryResponse
from app.services.query_service import QueryService

router = APIRouter(prefix="/query", tags=["query"])


@lru_cache(maxsize=1)
def get_query_service() -> QueryService:
    """Return a cached QueryService instance built from Settings."""
    return QueryService.from_settings()


@router.post("", response_model=QueryResponse)
def query_rag(
    payload: QueryRequest,
    service: QueryService = Depends(get_query_service),
) -> QueryResponse:
    return handle_query(payload, service)
