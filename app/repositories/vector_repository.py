from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from app.config.settings import Settings


class VectorRepositoryClient:
    """Repository wrapper around Qdrant and LangChain's QdrantVectorStore."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embeddings: Embeddings,
        search_k: int = 10,
    ) -> None:
        if search_k < 1:
            raise ValueError("search_k must be at least 1")

        self.client = client
        self.collection_name = collection_name
        self.search_k = search_k
        self.embeddings = embeddings
        self.store = QdrantVectorStore(
            client=self.client,
            collection_name=self.collection_name,
            embedding=self.embeddings,
        )

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "VectorRepositoryClient":
        """Build a VectorRepositoryClient using configuration from Settings."""
        cfg = settings or Settings()
        client = QdrantClient(url=cfg.qdrant_url)
        embeddings = OpenAIEmbeddings(
            model=cfg.csrag_embedding_model,
            api_key=cfg.openai_api_key,
        )
        return cls(
            client=client,
            collection_name=cfg.csrag_qdrant_collection,
            embeddings=embeddings,
            search_k=cfg.csrag_search_k,
        )
