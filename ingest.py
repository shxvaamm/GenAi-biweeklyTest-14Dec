import argparse
import re
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

PDF_PATH = Path("data/novapay_global_hr_manual_50p.pdf")
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "novapay_hr_manual"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

HEADER_FOOTER_PATTERNS = [
    re.compile(
        r"^NovaPay Global Human Resources, Compensation & Benefits Manual - Official Reference Corpus$"
    ),
    re.compile(r"^Document Page \d+ of \d+$"),
    re.compile(r"^Page \d+ of \d+\s*\|\s*Confidential Assessment Corpus - Do Not Distribute$"),
]


def clean_page_text(raw_text: str) -> str:
    """Remove repeating page header and footer lines and normalize whitespace."""
    cleaned_lines = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if any(pattern.match(stripped) for pattern in HEADER_FOOTER_PATTERNS):
            continue
        cleaned_lines.append(stripped)
    return "\n".join(cleaned_lines)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks of roughly `chunk_size` characters."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on a newline or space near the end of the window
            break_pos = text.rfind("\n", start + overlap, end)
            if break_pos == -1:
                break_pos = text.rfind(" ", start + overlap, end)
            if break_pos != -1 and break_pos > start:
                end = break_pos

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def extract_and_chunk_pdf(pdf_path: Path) -> tuple[list[str], list[str], list[dict]]:
    """Extract text page by page from PDF and chunk without crossing page boundaries."""
    reader = PdfReader(str(pdf_path))
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []

    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = clean_page_text(raw_text)
        page_chunks = chunk_text(cleaned)
        for chunk_idx, chunk in enumerate(page_chunks):
            chunk_id = f"p{page_idx}_c{chunk_idx}"
            ids.append(chunk_id)
            documents.append(chunk)
            metadatas.append({"page": page_idx, "chunk_id": chunk_id})

    return ids, documents, metadatas


def ingest_pdf(rebuild: bool = False) -> chromadb.Collection:
    """Ingest PDF into ChromaDB, or load existing collection if already populated."""
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    if rebuild:
        try:
            client.delete_collection(name=COLLECTION_NAME)
            print(f"Deleted existing collection '{COLLECTION_NAME}' for rebuild.")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    existing_count = collection.count()
    if existing_count > 0 and not rebuild:
        print(
            f"Loaded existing collection '{COLLECTION_NAME}' with {existing_count} chunks "
            "(skipping re-embedding)."
        )
        return collection

    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found at {PDF_PATH}")

    print(f"Extracting and chunking {PDF_PATH}...")
    ids, documents, metadatas = extract_and_chunk_pdf(PDF_PATH)
    print(f"Generated {len(documents)} chunks across {PDF_PATH.name}.")

    print(f"Loading embedding model '{EMBEDDING_MODEL_NAME}'...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    embeddings = model.encode(documents, show_progress_bar=True).tolist()

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    print(f"Stored {len(documents)} chunks in ChromaDB at '{CHROMA_DIR}'.")
    return collection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest NovaPay HR Manual PDF into ChromaDB.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and rebuild the ChromaDB collection from scratch.",
    )
    args = parser.parse_args()
    ingest_pdf(rebuild=args.rebuild)
