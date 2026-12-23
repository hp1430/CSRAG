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

