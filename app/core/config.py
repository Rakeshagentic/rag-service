from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    # OpenAI Configuration
    openai_api_key: str = "dummy_openai_api_key"
    openai_model_chat: str = "gpt-4-turbo-preview"
    openai_model_embedding: str = "text-embedding-ada-002"

    # API Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_reload: bool = True

    # RAG Configuration
    chunk_size: int = 512
    chunk_overlap: int = 50
    max_chunks_retrieval: int = 10
    similarity_threshold: float = 0.7

    # Vector Store Configuration
    vector_dimension: int = 1536  # OpenAI text-embedding-ada-002
    top_k_results: int = 5

    # Database Configuration
    database_path: str = "./data/rag_database.db"

    # NER Configuration
    ner_model: str = "en_core_web_sm"
    extract_entities: List[str] = ["PERSON", "ORG", "GPE", "MONEY", "DATE"]

    # Logging Configuration
    log_level: str = "INFO"
    log_format: str = "json"

    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()
