"""Configuration settings for ResearchMate."""

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Centralized application settings."""

    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )

    chroma_dir: Path = BASE_DIR / "chroma_db"
    collection_name: str = "research_papers"

    # Chunking parameters
    chunk_size: int = 900
    chunk_overlap: int = 150

    # Retrieval parameters
    top_k: int = 5
    fetch_k: int = 15  # Candidate pool for MMR diversity


settings = Settings()

