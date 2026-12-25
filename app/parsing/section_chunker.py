from chonkie import MarkdownChef, OverlapRefinery, RecursiveChunker, TableChunker
from langchain_core.documents import Document

from app.config.settings import Settings


class SectionChunker:
    """Chunk markdown sections into overlapping text and table chunks using Chonkie."""

    def __init__(self, chunk_size: int, overlap: int) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        if overlap < 0:
            raise ValueError("overlap must be at least 0")
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chef = MarkdownChef(tokenizer="word")
        self.text_chunker = RecursiveChunker(tokenizer="word", chunk_size=chunk_size)
        self.table_chunker = TableChunker(tokenizer="word", chunk_size=chunk_size)
        self.overlap_refinery = OverlapRefinery(tokenizer="word", context_size=overlap)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "SectionChunker":
        """Build a SectionChunker using chunk configuration from Settings."""
        cfg = settings or Settings()
        return cls(
            chunk_size=cfg.csrag_chunk_size_words,
            overlap=cfg.csrag_chunk_overlap_words,
        )

    def _split_table(self, table: str) -> list[str]:
        """Collapse markdown table padding and split it into stripped chunks."""
        compact = _collapse_padding(table)
        chunks = self.table_chunker.chunk_table(compact)
        return [chunk.text.strip() for chunk in chunks if chunk.text.strip()]

    def _split_text(self, text: str) -> list[str]:
        """Collapse text padding and split into overlapping chunks if needed."""
        compact = _collapse_padding(text)
        if not compact:
            return []
        if _word_count(compact) <= self.chunk_size:
            return [compact]

        chunks = self.text_chunker.chunk(compact)
        chunks = self.overlap_refinery.refine(chunks)

        parts: list[str] = []
        for chunk in chunks:
            piece = chunk.text.strip()
            context = getattr(chunk, "context", None)
            if context:
                context_text = str(context).strip()
                if context_text:
                    piece = f"{context_text}\n\n{piece}" if piece else context_text
            if piece:
                parts.append(piece)
        return parts

def _document(text: str, title: str, source: str) -> Document:
    return Document(
        page_content=text,
        metadata={
            "section_title": title,
            "source": source
        }
    )

def _collapse_padding(text: str) -> str:
    return "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())

def _with_title(part: str, title: str) -> str:
    prefix = f"Section: {title}"
    if part.startswith(prefix):
        return part

    return f"{prefix}\n\n{part}"

def _word_count(text: str) -> int:
    return len(text.split())