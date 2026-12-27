from typing import Any

from app.schemas.generation import GeneratedAnswer


_GROUNDED_PROMPT = """Answer the query using only the provided context.
If the context is missing the facts needed to answer, set abstained to true and keep the answer short.
Do not use outside knowledge.

Query:
{query}

Context:
{context}
"""

class StructuredLLM:
    def invoke(self, input: str) -> Any: ...

class GenerationGateway:
    """CSRAG feneration related function. " frounded answers, direct answers and claim focused rewrites"""

    def __init__(
        self,
        *,
        answer_llm: StructuredLLM,
        rewrite_llm: StructuredLLM
    ) -> None:
        self._answer_llm = answer_llm
        self._rewrite_llm = rewrite_llm

    def generate_grounded(self, query: str, context: str) -> GeneratedAnswer:
        return self._answer(
            self._answer_llm,
            _GROUNDED_PROMPT.format(query=query, context=context)
        )

    def _answer(self, llm: StructuredLLM, prompt: str) -> GeneratedAnswer:
        """CSRAG generate helper : parse a structured answer or abstain on failure"""

        try:
            response = llm.invoke(prompt)
            parsed = _as_answer(response)
        except Exception:
            parsed = None
        
        if parsed is None:
            return GeneratedAnswer(answer="", abstained=True)
        if not parsed.answer.strip():
            return GeneratedAnswer(answer=parsed.answer, abstained=True)
        return parsed

def _as_answer(result: Any) -> GeneratedAnswer | None:
    if isinstance(result, GeneratedAnswer):
        return result
    if isinstance(result, dict):
        return GeneratedAnswer.model_validate(result)
    return None