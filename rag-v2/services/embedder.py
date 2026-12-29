import logging
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from apps.core.config import settings

logger = logging.getLogger(__name__)

embeddings = OpenAIEmbeddings(
    model=settings.embedding_model, api_key=settings.openai_api_key
)


# Turns every chunk into a vector (OpenAI) and stores them in an in-memory FAISS index.
# Nothing is saved to disk: the index lives only for this request (stateless).
def build_vector_store(docs: list[Document]) -> FAISS:
    store = FAISS.from_documents(docs, embeddings)
    logger.info(f"FAISS index built with {store.index.ntotal} vectors")
    return store
