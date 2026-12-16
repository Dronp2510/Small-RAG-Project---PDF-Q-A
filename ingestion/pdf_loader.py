
import pymupdf as fitz


def _extract_pages(pdf_document):
    """Extract text page by page while retaining page numbers."""

    extracted_pages = []

    try:
        for page_index, page in enumerate(pdf_document):
            page_text = page.get_text("text")

            extracted_pages.append({
                "page_number": page_index + 1,
                "text": page_text.strip()
            })

    finally:
        pdf_document.close()

    return extracted_pages


def extract_pdf_text(pdf_path):
    """Extract PDF text from a file path."""

    pdf_document = fitz.open(pdf_path)
    return _extract_pages(pdf_document)


def extract_pdf_text_from_bytes(pdf_bytes):
    """Extract PDF text directly from uploaded PDF bytes."""

    if not pdf_bytes:
        raise ValueError("Uploaded PDF is empty.")

    pdf_document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    return _extract_pages(pdf_document)
