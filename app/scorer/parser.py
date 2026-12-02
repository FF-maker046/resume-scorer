"""
Comprehensive resume document parser:
Supports Word (.docx, .doc), PDF (text & OCR scanned), Plain text, and Images (.jpg, .png).
Handles Word Drawing Canvas, Shapes, Grouped Text Boxes, and Tables.
"""
import importlib.util
import io
import os
import re
import tempfile
import threading
from typing import Optional

# Lock to prevent concurrent Windows COM Office automation collisions
_COM_LOCK = threading.Lock()


def has_ocr_support() -> bool:
    """Return True if RapidOCR runtime is installed for image/scanned-PDF extraction."""
    return importlib.util.find_spec("rapidocr_onnxruntime") is not None


def normalize_extracted_text(text: str) -> str:
    """Normalize line endings (\r\n and standalone \r from Word shapes) and clean noise."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x07", " ").replace("\x00", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line).strip()


def extract_text_from_txt(file_bytes: bytes) -> str:
    """Extract text from TXT with multiple encoding fallbacks."""
    for encoding in ("utf-8", "gb18030", "gbk", "utf-16", "latin1"):
        try:
            return file_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return file_bytes.decode("utf-8", errors="ignore")


def extract_text_from_docx(file_bytes: bytes) -> str:
    """
    Extract text from DOCX using python-docx.
    Traverses standard paragraphs, tables, and XML drawing text boxes (w:txbxContent).
    """
    texts = []
    try:
        import docx
        doc = docx.Document(io.BytesIO(file_bytes))
        for p in doc.paragraphs:
            if p.text.strip():
                texts.append(p.text.strip())

        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    texts.append(row_text)

        # Extract text boxes inside shapes and drawings (w:txbxContent)
        for elem in doc.element.iter():
            if elem.tag.endswith("txbxContent"):
                for p in elem.iter():
                    if p.tag.endswith("}t") and p.text and p.text.strip():
                        texts.append(p.text.strip())

        if texts:
            return "\n".join(texts).strip()
    except Exception as e:
        pass

    return "\n".join(texts).strip()


def extract_text_from_doc(file_bytes: bytes) -> str:
    """
    Extract text from legacy Word 97-2003 (.doc) binary OLE files.
    On Windows, leverages Word or WPS COM automation to read paragraphs, tables,
    and grouped shapes / text boxes (Drawing Canvas).
    """
    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, f"temp_resume_{os.getpid()}_{os.urandom(4).hex()}.doc")

    try:
        with open(temp_path, "wb") as f:
            f.write(file_bytes)

        # 1. Try Windows COM (Word or WPS) with thread lock protection
        word_app = None
        doc = None
        with _COM_LOCK:
            try:
                import pythoncom
                pythoncom.CoInitialize()
            except Exception:
                pass
            try:
                import win32com.client
                for prog_id in ("Word.Application", "KWPS.Application"):
                    try:
                        try:
                            word_app = win32com.client.DispatchEx(prog_id)
                        except Exception:
                            word_app = win32com.client.Dispatch(prog_id)
                        word_app.Visible = False
                        word_app.DisplayAlerts = 0
                        break
                    except Exception:
                        word_app = None

                if word_app:
                    doc = word_app.Documents.Open(os.path.abspath(temp_path), ReadOnly=True)
                    texts = []

                    # Body paragraphs
                    for p in doc.Paragraphs:
                        t = p.Range.Text.strip()
                        if t:
                            texts.append(t)

                    # Tables
                    for t in doc.Tables:
                        for r in t.Rows:
                            cells = [c.Range.Text.strip().replace("\r\x07", "") for c in r.Cells if c.Range.Text.strip()]
                            if cells:
                                texts.append(" | ".join(cells))

                    # Recursive Shape & TextFrame extraction (essential for styled resumes)
                    def get_shape_text(s):
                        sub_texts = []
                        try:
                            if s.Type == 6:  # msoGroup
                                for i in range(1, s.GroupItems.Count + 1):
                                    sub_texts.extend(get_shape_text(s.GroupItems(i)))
                            elif s.TextFrame and s.TextFrame.HasText:
                                st = s.TextFrame.TextRange.Text.strip()
                                if st:
                                    sub_texts.append(st)
                        except Exception:
                            pass
                        return sub_texts

                    for i in range(1, doc.Shapes.Count + 1):
                        texts.extend(get_shape_text(doc.Shapes(i)))

                    doc.Close(False)
                    doc = None
                    word_app.Quit()
                    word_app = None

                    if texts:
                        return normalize_extracted_text("\n".join(texts))
            except Exception:
                if doc:
                    try:
                        doc.Close(False)
                    except Exception:
                        pass
                if word_app:
                    try:
                        word_app.Quit()
                    except Exception:
                        pass
            finally:
                try:
                    import pythoncom
                    pythoncom.CoUninitialize()
                except Exception:
                    pass

        # 2. Fallback: Pure python OLE stream text extraction
        try:
            import olefile
            if olefile.isOleFile(temp_path):
                ole = olefile.OleFileIO(temp_path)
                if ole.exists("WordDocument"):
                    stream = ole.openstream("WordDocument").read()
                    # Extract continuous ascii and utf-16 text chunks
                    chunks = []
                    # Simple decode scan
                    for enc in ("utf-16le", "gb18030", "gbk"):
                        try:
                            decoded = stream.decode(enc, errors="ignore")
                            words = re.findall(r"[\u4e00-\u9fa5A-Za-z0-9@._:\-\s]{4,}", decoded)
                            if len(words) > 5:
                                chunks.extend(words)
                        except Exception:
                            pass
                    if chunks:
                        return "\n".join(chunks)
        except Exception:
            pass

    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass

    return ""


def _extract_pdf_page_layout_aware(page) -> str:
    """
    Extract text blocks respecting two-column resume layouts.
    Detects left sidebar + right main column using block x-coordinates so text doesn't interleave.
    """
    blocks = page.get_text("blocks")
    text_blocks = [b for b in blocks if b[6] == 0 and b[4] and b[4].strip()]
    if not text_blocks:
        return page.get_text() or ""

    page_w = page.rect.width or 595.0

    # Check if page exhibits a clear 2-column layout (narrow left blocks + right blocks)
    left_blocks = [b for b in text_blocks if b[2] <= page_w * 0.48]
    right_blocks = [b for b in text_blocks if b[0] >= page_w * 0.32 and b not in left_blocks]
    span_blocks = [b for b in text_blocks if b not in left_blocks and b not in right_blocks]

    if len(left_blocks) >= 2 and len(right_blocks) >= 2:
        top_spans = sorted([b for b in span_blocks if b[1] < page.rect.height * 0.2], key=lambda b: (round(b[1], 1), b[0]))
        other_spans = sorted([b for b in span_blocks if b not in top_spans], key=lambda b: (round(b[1], 1), b[0]))
        left_sorted = sorted(left_blocks, key=lambda b: (round(b[1], 1), b[0]))
        right_sorted = sorted(right_blocks, key=lambda b: (round(b[1], 1), b[0]))
        ordered = top_spans + left_sorted + right_sorted + other_spans
    else:
        ordered = sorted(text_blocks, key=lambda b: (round(b[1] / 6.0), b[0]))

    return "\n".join(b[4].strip() for b in ordered if b[4].strip())


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from PDF using PyMuPDF (layout-aware) / pypdf, with OCR fallback for scanned PDFs."""
    text_chunks = []

    # 1. Try PyMuPDF (pymupdf / fitz)
    try:
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for page in doc:
            t = _extract_pdf_page_layout_aware(page)
            if t and t.strip():
                text_chunks.append(t.strip())

        # If text is sufficient, return
        combined = "\n".join(text_chunks).strip()
        if len(combined) >= 50:
            return combined

        # Otherwise: Image-only / Scanned PDF fallback via RapidOCR
        ocr_chunks = []
        try:
            from rapidocr_onnxruntime import RapidOCR
            ocr = RapidOCR()
            for page in doc:
                pix = page.get_pixmap(dpi=150)
                img_bytes = pix.tobytes("png")
                ocr_result, _ = ocr(img_bytes)
                if ocr_result:
                    for line in ocr_result:
                        ocr_chunks.append(line[1])
            if ocr_chunks:
                return "\n".join(ocr_chunks).strip()
        except Exception:
            pass

        if combined:
            return combined
    except Exception:
        pass

    # 2. Try pypdf backup
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(file_bytes))
        for page in reader.pages:
            t = page.extract_text()
            if t and t.strip():
                text_chunks.append(t.strip())
        if text_chunks:
            return "\n".join(text_chunks).strip()
    except Exception:
        pass

    return "\n".join(text_chunks).strip()


def extract_text_from_image(file_bytes: bytes) -> str:
    """Extract text from JPG/PNG images using RapidOCR."""
    try:
        from rapidocr_onnxruntime import RapidOCR
        ocr = RapidOCR()
        ocr_result, _ = ocr(file_bytes)
        if ocr_result:
            return "\n".join(line[1] for line in ocr_result).strip()
    except Exception:
        pass
    return ""


def extract_text(file_bytes: bytes, filename: str) -> str:
    """Detect file type by extension and extract resume text cleanly."""
    lower = filename.lower()
    if lower.endswith(".doc"):
        raw = extract_text_from_doc(file_bytes)
    elif lower.endswith(".docx"):
        raw = extract_text_from_docx(file_bytes)
        if not raw or len(raw) < 10:
            raw = extract_text_from_doc(file_bytes)
    elif lower.endswith(".pdf"):
        raw = extract_text_from_pdf(file_bytes)
    elif lower.endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
        raw = extract_text_from_image(file_bytes)
    else:
        raw = extract_text_from_txt(file_bytes)
    return normalize_extracted_text(raw)
