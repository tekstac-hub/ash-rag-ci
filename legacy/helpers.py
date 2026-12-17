"""Legacy chunking helpers. In Step 3.1 you move these functions into the rag_lib package."""

import re

_PAGE_MARKER = re.compile(r"-{2,}\s*page\s+\d+\s*-{2,}", re.IGNORECASE)


def clean_text(text):
    """Remove page markers such as '--- page 3 ---' and collapse whitespace."""
    if text is None:
        return ""
    text = _PAGE_MARKER.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text, chunk_size=400, overlap=40):
    """Split cleaned text into chunks of at most chunk_size words.

    Consecutive chunks share `overlap` words.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    words = clean_text(text).split()
    if not words:
        return []
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + chunk_size]))
        if start + chunk_size >= len(words):
            break
    return chunks


def truncate_words(text, max_words):
    """Keep the first max_words words (used for the answer's context budget)."""
    if max_words <= 0:
        return ""
    return " ".join(clean_text(text).split()[:max_words])
