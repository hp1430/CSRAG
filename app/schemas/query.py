from qdrant_client._pydantic_compat import model_config
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.decision import SupportLabel, Verdict
from app.schemas.retrieval import ChunkOrigin


class QueryRequest(BaseModel):
    """CSRAG query submitted by a client"""

    model_config = ConfigDict(frozen=True)

    query: str = Field(min_length=1)

    @field_validator("query")
    @classmethod
    def query_is_present(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("query is required")
        return text

class QuerySource(BaseModel):
    """One retrieved passage cited with a CSRAG answer."""

    model_config = ConfigDict(frozen=True)

    content: str
    source: str = ""
    section_title: str = ""
    document_id: str = ""
    origin: ChunkOrigin = "local"

class QueryResponse(BaseModel):
    """Public CSRAG answer plus the sources used to produce it."""

    model_config = ConfigDict(frozen=True)

    query: str
    answer: str
    abstained: bool
    support: SupportLabel | None = None
    verdict: Verdict | None = None
    sources: list[QuerySource] = Field(default_factory=list)