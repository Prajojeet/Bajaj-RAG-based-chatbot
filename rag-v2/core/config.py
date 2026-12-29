from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Auth
    bearer_token: str
    # Model
    openai_api_key: str
    qa_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    api_prefix: str = "/prajo"  # Just to be used in the route in main.py
    # chunking
    combine_text_under_n_chars: int = 200
    new_after_n_chars: int = 800
    max_characters: int = 1200
    # baseline chunker for the benchmark (similar chunk size, so we compare strategy, not size)
    baseline_chunk_size: int = 1000
    baseline_chunk_overlap: int = 100
    # Retrieval
    candidates_k: int = 10  # each retriever (BM25, FAISS) returns this many candidates
    final_k: int = 10  # chunks kept after RRF fusion (also the "@10" in recall@10)

    model_config = SettingsConfigDict(env_file=".env")


settings = Settings()
