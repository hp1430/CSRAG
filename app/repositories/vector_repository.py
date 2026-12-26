from uuid import UUID

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    VectorParams,
)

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
        self._ensure_collection()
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

    def _ensure_collection(self) -> None:
        """Create the Qdrant collection if it does not already exist."""
        if self.client.collection_exists(self.collection_name):
            return
        vector_size = len(self.embeddings.embed_query("dimension probe"))
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    def _ensure_document(self, document_id: UUID) -> bool:
        """Return True if any point for document_id exists in the collection."""
        self._ensure_collection()
        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="metadata.document_id",
                        match=MatchValue(value=str(document_id)),
                    )
                ]
            ),
            limit=1,
            with_payload=False,
            with_vectors=False,
        )
        return bool(points)

    def upsert(self, document_id: UUID, documents: list[Document]) -> list[str]:
        """Attach document_id metadata to each chunk and upsert them into Qdrant."""
        if not documents:
            return []

        self._ensure_collection()
        prepared: list[Document] = []
        for doc in documents:
            metadata = dict(doc.metadata)
            metadata["document_id"] = str(document_id)
            prepared.append(Document(page_content=doc.page_content, metadata=metadata))

        return self.store.add_documents(prepared)

    def search(self, query: str, k: int | None = None) -> list[Document]:
        """Run a similarity search against the Qdrant vector store."""
        limit = self.search_k if k is None else k
        if limit < 1:
            raise ValueError("k must be at least 1")
        return self.store.similarity_search(query, k=limit)

    def delete(self, document_id: UUID) -> UUID | None:
        """Delete all points for document_id; return document_id if found else None."""
        if not self._ensure_document(document_id):
            return None
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="metadata.document_id",
                            match=MatchValue(value=str(document_id)),
                        )
                    ]
                )
            ),
        )
        return document_id
