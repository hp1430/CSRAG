from typing import Any

from langchain_tavily import TavilySearch

from app.config.settings import Settings
from app.schemas.retrieval import RetrievedChunk


class TavilyWebSearch:
    """CRAG web expand step via Tavily."""

    def __init__(
        self,
        *,
        api_key: str,
        max_results: int = 5,
        client: Any = None,
    ) -> None:
        if max_results < 1:
            raise ValueError("max_results must be at least 1")

        self._api_key = api_key
        self._max_results = max_results
        if client is not None:
            self._client = client
        else:
            self._client = TavilySearch(
                tavily_api_key=api_key,
                max_results=max_results,
            )

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        max_results: int = 5,
        client: Any = None,
    ) -> "TavilyWebSearch":
        """Build a TavilyWebSearch client using configuration from Settings."""
        cfg = settings or Settings()
        return cls(
            api_key=cfg.tavily_api_key,
            max_results=max_results,
            client=client,
        )

    def search(self, query: str) -> list[RetrievedChunk]:
        """Run a Tavily web search and return results as RetrievedChunk items."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        try:
            raw_results = self._client.invoke({"query": cleaned_query})
        except Exception:
            return []

        chunks: list[RetrievedChunk] = []
        for item in _results_from_payload(raw_results):
            content = str(item.get("content") or "").strip()
            if not content:
                continue
            chunks.append(
                RetrievedChunk(
                    content=content,
                    source=str(item.get("url") or "").strip(),
                    section_title=str(item.get("title") or "").strip(),
                    origin="web",
                )
            )
        return chunks


def _results_from_payload(payload: Any) -> list[dict[str, Any]]:
    """Extract a list of result dicts from a Tavily response payload."""
    if isinstance(payload, dict):
        items = payload.get("results") or []
    elif isinstance(payload, list):
        items = payload
    else:
        return []
    return [item for item in items if isinstance(item, dict)]
