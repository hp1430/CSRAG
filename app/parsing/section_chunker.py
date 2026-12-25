from chonkie import (
    MarkdownChef,
    OverlapRefinery,
    RecursiveChunker,
    RecursiveLevel,
    RecursiveRules,
    TableChunker,
)
from langchain_core.documents import Document

from app.config.settings import Settings
from app.schemas.pdf import PDFSection

_WHOLE_SECTION_WORD_COUNT_THRESHOLD = 800

_RULES = RecursiveRules(
    levels=[
        RecursiveLevel(delimiters=["\n\n", "\r\n", "\n"]),
        RecursiveLevel(delimiters=[". ", "! ", "? "]),
        RecursiveLevel(whitespace=True),
        RecursiveLevel(),
    ]
)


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
        self.text_chunker = RecursiveChunker(
            tokenizer="word",
            chunk_size=chunk_size,
            rules=_RULES,
        )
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
        chunks = self.table_chunker.chunk(compact)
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

    def _split(self, content: str) -> list[str]:
        """Parse markdown content and split text and tables in reading order."""
        parsed = self.chef.parse(content)
        entries: list[tuple[int, str, str]] = [
            (chunk.start_index, "text", chunk.text) for chunk in parsed.chunks
        ]
        entries.extend(
            (table.start_index, "table", table.content) for table in parsed.tables
        )
        entries.sort(key=lambda entry: entry[0])

        parts: list[str] = []
        for _, kind, raw in entries:
            if kind == "table":
                parts.extend(self._split_table(raw))
            else:
                parts.extend(self._split_text(raw))
        return parts

    def _doc_creator(self, content: str, title: str, source: str) -> list[Document]:
        """Build LangChain Documents for a section, keeping short sections whole."""
        section_content = f"Section: {title}\n\n{content}"
        if _word_count(section_content) <= _WHOLE_SECTION_WORD_COUNT_THRESHOLD:
            return [_document(section_content, title, source)]

        parts = self._split(section_content)
        return [
            _document(_with_title(part, title), f"{title} (part {index})", source)
            for index, part in enumerate(parts, start=1)
        ]

    def chunk_sections(
        self,
        sections: list[PDFSection],
        source: str,
    ) -> list[Document]:
        """Chunk a list of PDFSection instances into LangChain Documents."""
        chunks: list[Document] = []
        for section in sections:
            content = section.content.strip()
            if content:
                chunks.extend(self._doc_creator(content, section.title, source))
        return chunks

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