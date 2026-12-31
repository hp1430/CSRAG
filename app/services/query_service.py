from typing import Any

from app.config.settings import Settings
from app.rag.crag_nodes import CragNodes
from app.rag.csrag_graph import compile_csrag_graph, invoke_csrag_graph
from app.rag.decision_gateway import DecisionGateway
from app.rag.generation_gateway import GenerationGateway
from app.rag.srag_nodes import SragNodes
from app.rag.state import GraphState
from app.rag.web_search import TavilyWebSearch
from app.repositories.vector_repository import VectorRepositoryClient
from app.schemas.query import QueryResponse, QuerySource


class QueryService:
    """Service layer that builds and invokes the hybrid CRAG + SRAG graph."""

    def __init__(
        self,
        *,
        graph: Any = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or Settings()
        if graph is not None:
            self._graph = graph
        else:
            retriever = VectorRepositoryClient.from_settings(self._settings)
            decisions = DecisionGateway.from_settings(self._settings)
            generation = GenerationGateway.from_settings(self._settings)
            web_search = (
                TavilyWebSearch.from_settings(self._settings)
                if self._settings.tavily_api_key
                else None
            )
            crag_nodes = CragNodes(
                retriever=retriever,  # type: ignore[arg-type]
                decisions=decisions,
                web_search=web_search,  # type: ignore[arg-type]
            )
            srag_nodes = SragNodes(decisions=decisions, generation=generation)
            self._graph = compile_csrag_graph(crag_nodes, srag_nodes)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "QueryService":
        """Build a QueryService using configuration from Settings."""
        return cls(settings=settings or Settings())

    def run_query(self, query: str) -> QueryResponse:
        """Execute the CSRAG graph for query and return a QueryResponse."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("query is required")

        initial_state = GraphState(query=cleaned_query)
        final_state = invoke_csrag_graph(self._graph, initial_state)

        sources = [
            QuerySource(
                content=doc.content,
                source=doc.source,
                section_title=doc.section_title,
                document_id=doc.document_id,
                origin=doc.origin,
            )
            for doc in final_state.documents
        ]
        return QueryResponse(
            query=cleaned_query,
            answer=final_state.answer,
            abstained=final_state.abstained,
            support=final_state.support,
            verdict=final_state.verdict,
            sources=sources,
        )

