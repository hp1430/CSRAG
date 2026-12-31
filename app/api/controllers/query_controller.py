from fastapi import HTTPException, status

from app.schemas.query import QueryRequest, QueryResponse
from app.services.query_service import QueryService


def handle_query(payload: QueryRequest, service: QueryService) -> QueryResponse:
    """Orchestrate a CSRAG query request and map errors to HTTP exceptions."""
    try:
        return service.run_query(payload.query)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process query",
        ) from exc
