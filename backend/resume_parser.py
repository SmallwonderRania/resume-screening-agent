"""
resume_parser.py
Extracts raw text from resumes in PDF, DOCX, or TXT format,
and makes a best-effort guess at the candidate's display name.
"""
import os
import re


def extract_text_from_pdf(path: str) -> str:
    import pdfplumber
    text_parts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text_parts.append(page_text)
    return "\n".join(text_parts)


def extract_text_from_docx(path: str) -> str:
    from docx import Document
    doc = Document(path)
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                parts.append(cell.text)
    return "\n".join(parts)


def extract_text_from_txt(path: str) -> str:
    for encoding in ("utf-8", "latin-1"):
        try:
            with open(path, "r", encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    with open(path, "rb") as f:
        return f.read().decode("utf-8", errors="ignore")


LOADERS = {
    ".pdf": extract_text_from_pdf,
    ".docx": extract_text_from_docx,
    ".txt": extract_text_from_txt,
}


def load_resume_text(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    loader = LOADERS.get(ext)
    if not loader:
        raise ValueError(f"Unsupported resume format: {ext} ({path})")
    text = loader(path)
    return re.sub(r"[ \t]+", " ", text).strip()


NAME_LINE_RE = re.compile(r"^[A-Z][a-zA-Z.'-]+(\s[A-Z][a-zA-Z.'-]+){1,3}$")


def guess_candidate_name(path: str, text: str) -> str:
    """Best-effort candidate name: first plausible 'name-shaped' line of the
    resume, falling back to a cleaned-up version of the filename."""
    for line in text.splitlines()[:6]:
        line = line.strip()
        if not line or "@" in line or any(ch.isdigit() for ch in line):
            continue
        if 2 <= len(line.split()) <= 4 and NAME_LINE_RE.match(line):
            return line
    stem = os.path.splitext(os.path.basename(path))[0]
    stem = re.sub(r"^(candidate|resume|cv)[_\-\s]*\d*[_\-\s]*", "", stem, flags=re.I)
    stem = re.sub(r"[_\-]+", " ", stem).strip()
    return stem.title() if stem else os.path.basename(path)
