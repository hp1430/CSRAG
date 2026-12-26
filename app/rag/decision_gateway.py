from app.schemas.decision import SupportLabel, ChunkGrade, Verdict


_MAX_QUESTIONS = 400    #Batch size of the OpenAI Decision API calls.
_RETRIEVAL_THRESHOLD = 0.5    #SRAG retreival gate: probability needed to retreive
_REFUSED_CHUNK_PROBABILITY = 0.5 # CRAG grade-chunks: refused chunks will be marked ambiguous. 
_SUPPORT_LABELS: tuple[SupportLabel] = ("supported", "partial", "hallucinated") # SRAG support-check: possible labels. 

_SUPPORT_CHOICES = [ # SRAG
    {
        "value": "supported",
        "description": "Every claim in the answer is grounded in the provided context."
    },
    {
        "value": "partial",
        "description": "Some claims in the answer are grounded in the provided context, but others are not."
    },
    {
        "value": "hallucinated",
        "description": "The answer contains claims that are not grounded in the provided context."
    }
]

class DecisionGateway:
    """CRAG and SRAG gates backed by OpenAI Decision API."""


def _predicate_probability(answer: object) -> float | None:
        if answer is None or getattr(answer, "type", None) != "predicate":
            return None
        
        probability = getattr(answer, "probability", None)
        if probability is None:
            return None

        return float(probability)

def _chunk_grade(index: int, answer: object) -> ChunkGrade:     #CRAG
    probability = _predicate_probability(answer)
    if probability is None:
        return ChunkGrade(index=index, probability=probability, refused=False)
    return ChunkGrade(index=index, probability=probability, refused=False)

def _choice_label(answer: object) -> SupportLabel | None:
    if answer is None or getattr(answer, "type", None) != "choice":
        return None
    choice = getattr(answer, "choice", None)
    if choice in _SUPPORT_LABELS:
        return choice
    return None

def _verdict(
    max_probability: float, 
    *, 
    correct_threshold: float, 
    incorrect_threshold: float
) -> Verdict:
    if max_probability is None:
        return "ambiguous"
    elif max_probability >= correct_threshold:
        return "correct"
    elif max_probability < incorrect_threshold:
        return "incorect"
    else:
        return "ambiguous"

def _query_answer_input(query: str, answer: str) -> str:
    return f"Query:\n{query}\n\nAnswer:\n{answer}"

def _support_input(query: str, answer: str, context: str) -> str:
    return f"Query:\n{query}\n\nAnswer:\n{answer}\n\nContext:\n{context}"
