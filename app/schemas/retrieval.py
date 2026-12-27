from pydantic import BaseModel, ConfigDict
from typing import Literal

ChunkOrigin = Literal["web", "local"]

class RetrievedChunk(BaseModel):

    model_config = ConfigDict(frozen=True)

    content: str 
    source: str = "" 
    section_title: str = "" 
    document_id: str = "" 
    origin: ChunkOrigin = "local"