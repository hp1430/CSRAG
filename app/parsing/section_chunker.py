from chonkie import MarkdownChef, OverlapRefinery, RecursiveChunker, TableChunker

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
