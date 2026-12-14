"""
Embedding model factory.

* gemini -> Google's `gemini-embedding-001` (needs GEMINI_API_KEY)
* local  -> Chroma's built-in all-MiniLM-L6-v2 ONNX model (free, offline,
            downloaded once by chromadb on first use)
"""

from langchain_core.embeddings import Embeddings

import config


class LocalMiniLMEmbeddings(Embeddings):
    """LangChain wrapper around ChromaDB's default local embedding model."""

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self._fn = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._fn(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def get_embeddings() -> Embeddings:
    if config.EMBEDDING_PROVIDER == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=config.GEMINI_EMBEDDING_MODEL,
            google_api_key=config.GEMINI_API_KEY,
        )
    return LocalMiniLMEmbeddings()
