"""
Step 2 of the RAG pipeline: find the chunks most relevant to a question.

Hybrid retrieval = dense vector search (ChromaDB, meaning-based)
                 + BM25 keyword search (exact terms, codes, numbers)
fused with Reciprocal Rank Fusion (RRF).

Why hybrid? 47 of the manual's 50 pages are near-identical boilerplate, so the
pages look very alike to an embedding model. Exact words like "amber",
"Return-to-Home" or "wind" are what single out the right page, and BM25
catches those reliably.

The BM25 index is rebuilt from the text already stored in ChromaDB, so no
embeddings are generated when the app starts.
"""

import re
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

import config
from embeddings import get_embeddings

STOPWORDS = set("""
a an the of to in on at for by with from and or is are was were be been being do does did
what which who whom whose when where why how can could should would will may might must
this that these those it its as into than then there their them they you your x9 aerovantage
""".split())

NUMBER_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
                "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    tokens = [NUMBER_WORDS.get(t, t) for t in tokens]
    return [t for t in tokens if t not in STOPWORDS]


class HybridRetriever:
    def __init__(self) -> None:
        config.validate()
        self.store = Chroma(
            collection_name=config.COLLECTION_NAME,
            embedding_function=get_embeddings(),
            persist_directory=str(config.CHROMA_DIR),
        )
        data = self.store.get(include=["documents", "metadatas"])
        if not data["ids"]:
            raise SystemExit("The vector store is empty. Run `python main.py ingest` first.")
        self.docs = [
            Document(page_content=text, metadata=meta, id=chunk_id)
            for chunk_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"])
        ]
        self.bm25 = BM25Okapi([tokenize(d.page_content) for d in self.docs])

    def dense_search(self, question: str, k: int) -> list[Document]:
        return self.store.similarity_search(question, k=k)

    def keyword_search(self, question: str, k: int) -> list[Document]:
        scores = self.bm25.get_scores(tokenize(question))
        ranked = sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)
        return [self.docs[i] for i in ranked[:k] if scores[i] > 0]

    def retrieve(self, question: str, k: int = config.TOP_K) -> list[Document]:
        """Reciprocal Rank Fusion: score = sum(1 / (60 + rank)) over both lists."""
        fused: dict[str, float] = {}
        by_id: dict[str, Document] = {}
        for results in (self.dense_search(question, config.CANDIDATES_K),
                        self.keyword_search(question, config.CANDIDATES_K)):
            for rank, doc in enumerate(results, start=1):
                chunk_id = doc.metadata["chunk_id"]
                by_id[chunk_id] = doc
                fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (60 + rank)
        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [by_id[i] for i in best]


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    return HybridRetriever()
