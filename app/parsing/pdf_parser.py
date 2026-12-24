from app.schemas.pdf import PDFSection

_HEADINGS = {"title", "section_header"}
_SKIPPED = {"page_header", "page_footer"}
_ACCEPTED_STATUS = {"success", "partial_success"}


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


