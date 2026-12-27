from app.rag.decision_gateway import DecisionGateway
from app.rag.generation_gateway import GenerationGateway
from app.rag.state import GraphState


class SragNodes:
    """Self-RAG nodes: retrieval gate, generation, support check, and utility check."""

    def __init__(
        self,
        *,
        decisions: DecisionGateway,
        generation: GenerationGateway,
    ) -> None:
        self.decisions = decisions
        self.generation = generation

    def _decision_retrieval(self, state: GraphState) -> GraphState:
        """Decide whether retrieval is needed for the active query."""
        query = _find_active_query(state)
        result = self.decisions.decide_retrieval(query)
        return state.model_copy(update={"needs_retrieval": result.needs_retrieval})

    def _direct_generate(self, state: GraphState) -> GraphState:
        """Generate an answer directly without retrieval."""
        query = _find_active_query(state)
        result = self.generation.generate_direct(query)
        return state.model_copy(
            update={
                "answer": result.answer,
                "abstained": result.abstained,
            }
        )

    def _synthesize_answer(self, state: GraphState) -> GraphState:
        """Generate a grounded answer from the state's distilled or retrieved context."""
        query = _find_active_query(state)
        context = _context_prompt_state(state)
        result = self.generation.generate_grounded(query, context)
        return state.model_copy(
            update={
                "answer": result.answer,
                "abstained": result.abstained,
            }
        )

    def _support_check(self, state: GraphState) -> GraphState:
        """Check whether the generated answer is supported by the context."""
        query = _find_active_query(state)
        context = _context_prompt_state(state)
        result = self.decisions.check_support(query, state.answer, context)
        return state.model_copy(update={"support": result.label})

    def _utility_check(self, state: GraphState) -> GraphState:
        """Check whether the generated answer fully addresses the active query."""
        query = _find_active_query(state)
        result = self.decisions.check_utility(query, state.answer)
        return state.model_copy(update={"utility_sufficient": result.sufficient})

    def _rewrite_and_retry(self, state: GraphState) -> GraphState:
        """Rewrite the query based on unsupported claims and increment loop_count."""
        query = _find_active_query(state)
        context = _context_prompt_state(state)
        result = self.generation.rewrite(query, state.answer, context)
        seen_queries = list(state.seen_queries)
        if query and query not in seen_queries:
            seen_queries.append(query)
        return state.model_copy(
            update={
                "rewritten_query": result.rewritten_query,
                "seen_queries": seen_queries,
                "loop_count": state.loop_count + 1,
                "sub_queries": result.sub_queries,
                "unsupported_claims": result.unsupported_claims,
            }
        )


def _find_active_query(state: GraphState) -> str:
    """Return the stripped rewritten_query if present, otherwise the stripped query."""
    rewritten = (state.get("rewritten_query") or "").strip()
    if rewritten:
        return rewritten
    return (state.get("query") or "").strip()


def _context_prompt_state(state: GraphState) -> str:
    """Return distilled_context if present, otherwise join non-empty document contents."""
    distilled = (state.get("distilled_context") or "").strip()
    if distilled:
        return distilled
    return "\n\n".join(
        doc.content.strip()
        for doc in state.documents
        if doc.content.strip()
    )
