from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.config.settings import Settings
from app.schemas.pdf import ParsedPDF, PDFSection

_HEADINGS = {"title", "section_header"}
_SKIPPED = {"page_header", "page_footer"}
_ACCEPTED_STATUS = {"success", "partial_success"}


class PdfParser:
    """Validate a PDF, then convert it with Docling"""
    def __init__(
        self,
        *,
        max_pages: int,
        max_file_size_mb: int,
        do_ocr: bool,
        converter: object
    ) -> None:
        if max_pages < 1 or max_file_size_mb < 1:
            raise ValueError("max_pages and max_file_size_mb must be atleast 1")
        self.max_pages = max_pages
        self.max_bytes = max_file_size_mb * 1024 * 1024
        self.do_ocr = do_ocr
        self.converter = converter

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        converter: object = None,
    ) -> "PdfParser":
        """Build a PdfParser using PDF configuration from Settings."""
        cfg = settings or Settings()
        return cls(
            max_pages=cfg.csrag_pdf_max_pages,
            max_file_size_mb=cfg.csrag_pdf_max_file_size_mb,
            do_ocr=cfg.csrag_pdf_do_ocr,
            converter=converter,
        )

    def validate(self, pdf_path: str | Path) -> Path:
        """Validate a PDF file before parsing it with Docling."""
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")
        if not path.is_file():
            raise ValueError(f"PDF path is not a file: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a .pdf file, got: {path.suffix or path.name}")

        size_bytes = path.stat().st_size
        if size_bytes == 0:
            raise ValueError(f"PDF file is empty: {path}")
        if size_bytes > self.max_bytes:
            raise ValueError(
                f"PDF file size ({size_bytes} bytes) exceeds limit ({self.max_bytes} bytes): {path}"
            )

        try:
            reader = PdfReader(path)
            if reader.is_encrypted:
                raise ValueError(f"PDF file is encrypted and cannot be parsed: {path}")
            num_pages = len(reader.pages)
        except PdfReadError as exc:
            raise ValueError(f"Invalid or corrupted PDF file: {path}") from exc

        if num_pages < 1:
            raise ValueError(f"PDF file contains no pages: {path}")
        if num_pages > self.max_pages:
            raise ValueError(
                f"PDF page count ({num_pages}) exceeds limit ({self.max_pages}): {path}"
            )

        return path

    def _get_converter(self):
        """Return the cached Docling converter, creating it on first use."""
        if self.converter is None:
            self.converter = _build_docling_converter(do_ocr=self.do_ocr)
        return self.converter

    def parse(self, pdf_path: str | Path) -> ParsedPDF:
        """Validate a PDF file and parse it into a ParsedPDF using Docling."""
        path = self.validate(pdf_path)
        result = self._get_converter().convert(str(path))

        status = getattr(result, "status", None)
        if status is not None:
            status_value = str(getattr(status, "value", status)).strip().lower()
            if status_value not in _ACCEPTED_STATUS:
                raise RuntimeError(
                    f"Docling conversion failed with status '{status_value}': {path}"
                )

        doc = result.document
        sections = _sections_in_reading_order(doc)

        export_fn = getattr(doc, "export_to_markdown", None)
        if callable(export_fn):
            raw_text = str(export_fn() or "").strip()
        else:
            raw_text = "\n\n".join(section.content for section in sections)

        return ParsedPDF(sections=sections, raw_text=raw_text, source=str(path))


def _page_number(item: object) -> int | None:
    """Return the 1-based page number from an item's first provenance entry."""
    prov = getattr(item, "prov", None)
    if not prov:
        return None
    page_no = getattr(prov[0], "page_no", None)
    if isinstance(page_no, int) and not isinstance(page_no, bool):
        return page_no
    return None


def _label(element: object) -> str:
    """Return the normalized lowercase label string for a document element."""
    label = getattr(element, "label", None)
    if label is None:
        return ""
    value = getattr(label, "value", label)
    return str(value).strip().lower()


def _figure_text(item: object, doc: object) -> str:
    """Build a readable placeholder/caption string for a figure or image item."""
    caption_fn = getattr(item, "caption_text", None)
    if callable(caption_fn):
        caption = caption_fn(doc)
        if caption is not None:
            caption = str(caption).strip()
    else:
        caption = ""
    page = _page_number(item)
    is_image = _label(item) in {"picture", "image"}

    if caption and page is not None:
        return f"figure (page {page}): {caption}"
    if caption:
        return f"figure: {caption}"
    if is_image and page is not None:
        return f"figure on page {page}"
    if is_image:
        return "figure"
    return ""


def _table_markdown(item: object, doc: object) -> str:
    """Export a table item to stripped markdown, or an empty string if unavailable."""
    export_fn = getattr(item, "export_to_markdown", None)
    if not callable(export_fn):
        return ""
    markdown = export_fn(doc)
    if markdown is None:
        return ""
    return str(markdown).strip()


def _item_text(item: object) -> str:
    """Return the stripped text property of an item, or an empty string."""
    text = getattr(item, "text", None)
    if text is None:
        return ""
    return str(text).strip()


def _sections_in_reading_order(doc: object) -> list[PDFSection]:
    """Group document items into PDFSection instances in reading order."""
    sections: list[PDFSection] = []
    heading = ""
    parts: list[str] = []

    def _flush() -> None:
        nonlocal parts
        if parts:
            sections.append(PDFSection(title=heading, content="\n\n".join(parts)))
            parts = []

    for item, _ in doc.iterate_items():
        label = _label(item)
        if label in _SKIPPED:
            continue
        if label in _HEADINGS:
            _flush()
            heading = _item_text(item)
            continue
        if label == "table":
            chunk = _table_markdown(item, doc)
        elif label == "picture":
            chunk = _figure_text(item, doc)
        else:
            chunk = _item_text(item)
        if chunk:
            parts.append(chunk)

    _flush()
    return sections


def _build_docling_converter(
    do_ocr: bool = False,
    do_table_structure: bool = True,
    generate_page_images: bool = False,
    generate_picture_images: bool = False,
):
    """Create a Docling DocumentConverter configured for PDF parsing."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pipeline_options = PdfPipelineOptions(
        do_ocr=do_ocr,
        do_table_structure=do_table_structure,
        generate_page_images=generate_page_images,
        generate_picture_images=generate_picture_images,
    )
    if do_table_structure:
        pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE
        pipeline_options.table_structure_options.do_cell_matching = True
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )


