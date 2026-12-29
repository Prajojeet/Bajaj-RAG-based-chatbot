import logging
from unstructured.partition.auto import partition
from unstructured.chunking.title import chunk_by_title
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from apps.core.config import settings

logger = logging.getLogger(__name__)


# Step 1: parse any file type (PDF, DOCX, email, XLSX, HTML, images...) into typed elements.
# Parsing is the slow part (hi_res runs a layout model + OCR), so we do it once
# and then chunk the same elements in different ways.
def parse(url: str):
    logger.info(f"Partitioning document from URL: {url}")
    elements = partition(
        url=url,
        strategy="hi_res",  # layout model + text layer + OCR where needed
        infer_table_structure=True,  # tables get metadata.text_as_html
    )
    logger.info(f"Got {len(elements)} elements")
    return elements


# Step 2a: our method - structure-aware chunking (cuts on titles, keeps tables separate).
def chunk_structure_aware(elements) -> list[Document]:
    chunks = chunk_by_title(
        elements,
        combine_text_under_n_chars=settings.combine_text_under_n_chars,
        new_after_n_chars=settings.new_after_n_chars,
        max_characters=settings.max_characters,
    )

    docs = []
    for chunk in chunks:
        if not chunk.text.strip():
            continue
        docs.append(
            Document(
                page_content=chunk.text,
                metadata={
                    "page": chunk.metadata.page_number,
                    "type": chunk.category,  # CompositeElement / Table / TableChunk
                    "table_html": chunk.metadata.text_as_html,  # None for normal text chunks
                },
            )
        )

    logger.info(f"Structure-aware chunking -> {len(docs)} chunks")
    return docs


# Step 2b: baseline - plain recursive character splitting on the SAME parsed text.
# Only the chunker differs, so any score difference comes from chunking alone.
def chunk_recursive(elements) -> list[Document]:
    full_text = "\n\n".join(el.text for el in elements if el.text.strip())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.baseline_chunk_size,
        chunk_overlap=settings.baseline_chunk_overlap,
    )
    docs = splitter.create_documents([full_text])

    logger.info(f"Recursive chunking -> {len(docs)} chunks")
    return docs


# What the API uses
def extract_chunks(url: str) -> list[Document]:
    return chunk_structure_aware(parse(url))
