from collections.abc import Callable

from langgraph.graph import END, START, StateGraph

from app.rag.crag_nodes import CragNodes
from app.rag.routing import (
    route_after_grade,
    route_after_retrieval,
    route_after_rewrite,
    route_after_support,
    route_after_utility,
)
from app.rag.srag_nodes import SragNodes
from app.rag.state import GraphState

NodeFn = Callable[[GraphState], GraphState]


def expand_with_web_node(crag_nodes: CragNodes) -> NodeFn:
    """Call CRAG web expand, then count a retry when utility was insufficient."""

    def _expand_with_web(state: GraphState) -> GraphState:
        expanded = crag_nodes._expand_web_search(state)
        if expanded.utility_sufficient is False:
            return expanded.model_copy(update={"loop_count": expanded.loop_count + 1})
        return expanded

    return _expand_with_web


def create_csrag_nodes(
    crag_nodes: CragNodes,
    srag_nodes: SragNodes,
) -> dict[str, NodeFn]:
    """Assemble all node callables for the hybrid CRAG + SRAG graph."""
    return {
        "decide_retrieval": srag_nodes._decision_retrieval,
        "direct_generate": srag_nodes._direct_generate,
        "fetch_candidates": crag_nodes._fetch_candidates,
        "grade_chunks": crag_nodes._grade_chunks,
        "expand_with_web": expand_with_web_node(crag_nodes),
        "distill_context": crag_nodes._distill_context,
        "synthesize_answer": srag_nodes._synthesize_answer,
        "check_support": srag_nodes._support_check,
        "check_utility": srag_nodes._utility_check,
        "rewrite_and_retry": srag_nodes._rewrite_and_retry,
    }


def add_csrag_edges(graph: StateGraph) -> None:
    """Wire fixed edges for the hybrid CRAG + SRAG graph."""
    graph.add_edge(START, "decide_retrieval")
    graph.add_edge("direct_generate", "check_utility")
    graph.add_edge("fetch_candidates", "grade_chunks")
    graph.add_edge("expand_with_web", "distill_context")
    graph.add_edge("distill_context", "synthesize_answer")
    graph.add_edge("synthesize_answer", "check_support")


def add_csrag_routing(graph: StateGraph) -> None:
    """Wire conditional routing edges for the hybrid CRAG + SRAG graph."""
    graph.add_conditional_edges(
        "decide_retrieval",
        route_after_retrieval,
        {
            "fetch_candidates": "fetch_candidates",
            "direct_generate": "direct_generate",
        },
    )
    graph.add_conditional_edges(
        "grade_chunks",
        route_after_grade,
        {
            "distill_context": "distill_context",
            "expand_with_web": "expand_with_web",
        },
    )
    graph.add_conditional_edges(
        "check_support",
        route_after_support,
        {
            "check_utility": "check_utility",
            "rewrite_and_retry": "rewrite_and_retry",
        },
    )
    graph.add_conditional_edges(
        "rewrite_and_retry",
        route_after_rewrite,
        {
            "fetch_candidates": "fetch_candidates",
            "check_utility": "check_utility",
        },
    )
    graph.add_conditional_edges(
        "check_utility",
        route_after_utility,
        {
            "end": END,
            "expand_with_web": "expand_with_web",
        },
    )


def compile_csrag_graph(crag_nodes: CragNodes, srag_nodes: SragNodes):
    """Build, wire, and compile the hybrid CRAG + SRAG LangGraph workflow."""
    graph = StateGraph(GraphState)
    for name, node_fn in create_csrag_nodes(crag_nodes, srag_nodes).items():
        graph.add_node(name, node_fn)
    add_csrag_edges(graph)
    add_csrag_routing(graph)
    return graph.compile()


def invoke_csrag_graph(graph, state: GraphState) -> GraphState:
    """Invoke a compiled CSRAG graph and return the final GraphState."""
    result = graph.invoke(state)
    if isinstance(result, GraphState):
        return result
    return GraphState.model_validate(result)
