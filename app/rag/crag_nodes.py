from langchain_core.documents import Document
from chonkie import SentenceChunker

from app.rag.decision_gateway import DecisionGateway
from app.rag.state import GraphState
from app.rag.web_search import TavilyWebSearch
from app.schemas.retrieval import RetrievedChunk



_SENTENCE_CHUNKER = SentenceChunker(
    tokenizer="character",
    chunk_size=1,
    chunk_overlap=0,
    min_sentences_per_chunk=1,
    min_characters_per_sentence=1,
)

class ChunkRetriever:

    def search(
        self,
        query: str, 
        *, 
        k: int | None = None
    ) -> list[Document]: ...


class CragNodes:
    """CragNodes: search, grade, web_search, expand, and distance."""

    def __init__(
        self,
        *,
        retriever: ChunkRetriever,
        decisions: DecisionGateway,
        web_search: TavilyWebSearch,
    ) -> None:
        self.retriever = retriever
        self.decisions = decisions
        self.web_search = web_search

    def _fetch_candidates(self, state: GraphState) -> GraphState:
        """Search the vector store for the active query and return updated state."""
        query = _find_active_query(state)
        documents = [_from_document(doc) for doc in self.retriever.search(query)]
        return state.model_copy(
            update={
                "documents": documents,
                "distilled_content": "",
            }
        )

    def _grade_chunks(self, state: GraphState) -> GraphState:
        """Grade retrieved chunks against the active query and update verdict."""
        query = _find_active_query(state)
        passages = [doc.content for doc in state.documents]
        result = self.decisions.grade_chunks(query, passages)
        documents = [] if result.verdict == "incorrect" else list(state.documents)
        return state.model_copy(
            update={
                "verdict": result.verdict,
                "documents": documents,
            }
        )

    def _expand_web_search(self, state: GraphState) -> GraphState:
        """Expand candidate documents using Tavily web search."""
        if self.web_search is None:
            return state
        query = _find_active_query(state)
        web_documents = self.web_search.search(query)
        return state.model_copy(
            update={
                "documents": [*state.documents, *web_documents],
            }
        )

    def _distill_context(self, state: GraphState) -> GraphState:
        """Filter document sentences down to those relevant to the active query."""
        sentences = _split_sentences(state.documents)
        if not sentences:
            return state.model_copy(update={"distilled_context": ""})

        query = _find_active_query(state)
        decisions = self.decisions.keep_sentences(query, "", sentences)
        kept = [
            sentences[decision.index]
            for decision in decisions
            if decision.keep and 0 <= decision.index < len(sentences)
        ]
        return state.model_copy(update={"distilled_context": " ".join(kept)})


def _from_document(document: Document) -> RetrievedChunk:
    """Convert a LangChain Document into a local RetrievedChunk."""
    metadata = document.metadata or {}
    return RetrievedChunk(
        content=document.page_content,
        source=str(metadata.get("source") or ""),
        section_title=str(metadata.get("section_title") or ""),
        document_id=str(metadata.get("document_id") or ""),
        origin="local",
    )


def _split_sentences(documents: list[RetrievedChunk]) -> list[str]:
    """Split RetrievedChunk contents into a flat list of non-empty sentences."""
    sentences: list[str] = []
    for doc in documents:
        if not doc.content:
            continue
        for chunk in _SENTENCE_CHUNKER.chunk(doc.content):
            text = chunk.text.strip()
            if text:
                sentences.append(text)
    return sentences


def _find_active_query(state: GraphState) -> str:
    """Return the stripped rewritten_query if present, otherwise the stripped query."""
    rewritten = (state.get("rewritten_query") or "").strip()
    if rewritten:
        return rewritten
    return (state.get("query") or "").strip()