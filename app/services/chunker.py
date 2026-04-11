from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.core.config import Settings


def chunk_text(text: str, settings: Settings) -> list[str]:
    """
    Split text into overlapping chunks using RecursiveCharacterTextSplitter.
    Returns a list of chunk strings.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    # Filter out tiny, meaningless chunks
    return [c.strip() for c in chunks if len(c.strip()) > 30]
