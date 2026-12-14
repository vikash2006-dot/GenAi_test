"""
Step 1 of the RAG pipeline: PDF -> clean text -> chunks -> embeddings -> ChromaDB.

    python main.py ingest            # build once (skipped if already built)
    python main.py ingest --rebuild  # force a fresh build

The Chroma database is saved in ./chroma_db, so questions can be answered later
without generating any embeddings again.
"""

import hashlib
import re

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import config
from embeddings import get_embeddings

# Lines repeated on every page. They add noise to every chunk and make all
# 50 pages look alike to the retriever, so we strip them before chunking.
BOILERPLATE_PATTERNS = [
    r"^AeroVantage X9 Industrial Hexacopter Technical Maintenance Manual - Official Reference Corpus$",
    r"^Document Page \d+ of \d+$",
    r"^Page \d+ of \d+ \| Confidential Assessment Corpus - Do Not Distribute$",
    r"^=+$",
]


def file_sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_text(text: str) -> str:
    lines = []
    for line in text.splitlines():
        line = line.replace("’", "'").strip()
        if any(re.match(p, line) for p in BOILERPLATE_PATTERNS):
            continue
        lines.append(line)
    text = "\n".join(lines)
    # Re-join words hyphen-split across lines and collapse extra blank lines.
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_pages() -> list[Document]:
    """1. PDF INGESTION - one Document per page, with a 1-based page number."""
    if not config.PDF_PATH.exists():
        raise SystemExit(f"PDF not found: {config.PDF_PATH}\nPut the manual in the data/ folder.")
    reader = PdfReader(str(config.PDF_PATH))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append(Document(page_content=text,
                                  metadata={"page": number, "source": config.PDF_PATH.name}))
    return pages


def chunk_pages(pages: list[Document]) -> list[Document]:
    """2. CHUNKING - split each page separately so every chunk keeps its page number."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        # Prefer to break between sections/paragraphs, then lines, then sentences.
        separators=["\nSECTION ", "\nCHAPTER ", "\n\n", "\n", ". ", " ", ""],
        keep_separator="start",
    )
    chunks = []
    for page in pages:
        for i, chunk in enumerate(splitter.split_documents([page]), start=1):
            chunk.page_content = chunk.page_content.strip()
            chunk_id = f"p{chunk.metadata['page']:02d}-c{i}"
            chunk.metadata.update({"chunk_id": chunk_id})
            chunk.id = chunk_id
            chunks.append(chunk)
    return chunks


def collection_is_current(store: Chroma, pdf_hash: str) -> bool:
    data = store.get(limit=1, include=["metadatas"])
    if not data["ids"]:
        return False
    return data["metadatas"][0].get("pdf_sha256") == pdf_hash


def build_index(rebuild: bool = False) -> int:
    config.validate()
    pdf_hash = file_sha256(config.PDF_PATH) if config.PDF_PATH.exists() else ""
    store = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )

    if not rebuild and pdf_hash and collection_is_current(store, pdf_hash):
        count = len(store.get(include=[])["ids"])
        print(f"Vector store already built ({count} chunks) - reusing it. Use --rebuild to re-embed.")
        return count

    pages = load_pages()
    print(f"[1/4] Loaded {len(pages)} pages from {config.PDF_PATH.name}")

    chunks = chunk_pages(pages)
    for c in chunks:
        c.metadata["pdf_sha256"] = pdf_hash
    sizes = [len(c.page_content) for c in chunks]
    print(f"[2/4] Split into {len(chunks)} chunks "
          f"(size {config.CHUNK_SIZE}, overlap {config.CHUNK_OVERLAP}; "
          f"avg {sum(sizes) // len(sizes)} chars)")

    # 3 + 4. EMBEDDINGS + VECTOR DATABASE - start from an empty collection,
    # then embed every chunk and persist it to disk.
    store.reset_collection()
    print(f"[3/4] Embedding with '{config.EMBEDDING_PROVIDER}' provider ...")
    store.add_documents(chunks, ids=[c.id for c in chunks])
    print(f"[4/4] Saved {len(chunks)} vectors to ChromaDB at {config.CHROMA_DIR} "
          f"(collection '{config.COLLECTION_NAME}')")
    return len(chunks)


if __name__ == "__main__":
    import sys

    build_index(rebuild="--rebuild" in sys.argv)
