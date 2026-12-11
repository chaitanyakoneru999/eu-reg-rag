from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All project settings in one place. Values can be overridden in .env"""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_")

    # Folders
    data_dir: Path = Path("data")

    # Ollama models
    ollama_host: str = "http://localhost:11434"
    llm_model: str = "qwen3:8b"
    embed_model: str = "bge-m3"

    # Vector database (Qdrant local mode, saved in a folder)
    qdrant_path: Path = Path("data/qdrant")
    collection: str = "eu_regs"

    # Indexing
    sparse_model: str = "Qdrant/bm25"   # fastembed BM25 (keyword side of hybrid search)
    embed_batch_size: int = 32          # chunks sent to Ollama per request

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"   # downloaded helper models (e.g. BM25 config)


settings = Settings()