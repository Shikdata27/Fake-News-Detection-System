"""Text from an uploaded PDF, shared by the API and both Streamlit apps.

The same file must give the same text everywhere. The file is untrusted: the API caps size, pages
and characters; a caller may lift a cap with None.
"""
from __future__ import annotations

from io import BytesIO

from fakenews.service.schemas import MAX_TEXT, ErrorCode
from fakenews.text import normalize

MAX_PDF_BYTES = 5_000_000
MAX_PDF_PAGES = 30
MIN_PDF_CHARS = 40


class PdfError(Exception):
    """`code` is stable for API clients; the message is for people."""

    def __init__(self, message: str, code: ErrorCode = ErrorCode.pdf_unreadable):
        super().__init__(message)
        self.code = code


def extract_pdf(data: bytes, *, max_bytes: int | None = MAX_PDF_BYTES,
                max_pages: int | None = MAX_PDF_PAGES, max_chars: int | None = MAX_TEXT,
                min_chars: int = MIN_PDF_CHARS) -> tuple[str, bool]:
    """Return (text, truncated). Raises PdfError for anything that cannot be checked."""
    if max_bytes is not None and len(data) > max_bytes:
        raise PdfError(f"The PDF is larger than {max_bytes // 1_000_000} MB.", ErrorCode.payload_too_large)
    if b"%PDF-" not in data[:1024]:   # the file name and declared type are not trusted
        raise PdfError("That file is not a PDF.", ErrorCode.unsupported_file_type)
    try:
        from pypdf import PdfReader
        from pypdf.errors import FileNotDecryptedError

        reader = PdfReader(BytesIO(data))
        # PDFs that only restrict printing or copying are "encrypted" but open without a password
        try:
            pages = len(reader.pages)
            parts, total = [], 0
            for page in reader.pages[:max_pages]:
                parts.append(page.extract_text() or "")
                total += len(parts[-1])
                if max_chars is not None and total > max_chars:
                    break
        except FileNotDecryptedError as e:
            raise PdfError("Password-protected PDFs are not supported.") from e
    except PdfError:
        raise
    except Exception as e:   # malformed files raise many different things
        raise PdfError("The PDF could not be read.") from e
    # line breaks in a PDF are page layout, not the end of a sentence
    text = normalize(" ".join(parts))
    if len(text) < min_chars:
        raise PdfError("No text could be read from the PDF (a scanned image?).", ErrorCode.pdf_no_text)
    truncated = ((max_chars is not None and len(text) > max_chars)
                 or (max_pages is not None and pages > max_pages))
    return text[:max_chars], truncated
