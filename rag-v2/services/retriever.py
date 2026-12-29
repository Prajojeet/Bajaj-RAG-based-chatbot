import logging
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from apps.core.config import settings
from apps.services.embedder import build_vector_store

logger = logging.getLogger(__name__)


# Hybrid retriever = keyword search (BM25) + meaning search (FAISS), fused with RRF.
def build_retriever(docs: list[Document]) -> EnsembleRetriever:
    # Keyword search: good at exact terms like "Section 4.2", "30 days", "AYUSH"
    bm25 = BM25Retriever.from_documents(
        docs,
        k=settings.candidates_k,
        preprocess_func=lambda text: text.lower().split(),  # case-insensitive matching
    )

    # Meaning search: good at paraphrases like "pre-existing illness" vs "prior disease"
    dense = build_vector_store(docs).as_retriever(
        search_kwargs={"k": settings.candidates_k}
    )

    # Reciprocal Rank Fusion: score = sum of weight / (rank + 60) across both lists
    return EnsembleRetriever(retrievers=[bm25, dense], weights=[0.5, 0.5])


def retrieve(retriever: EnsembleRetriever, question: str) -> list[Document]:
    results = retriever.invoke(question)[: settings.final_k]
    logger.info(f"Retrieved {len(results)} chunks for: {question[:60]}")
    return results
