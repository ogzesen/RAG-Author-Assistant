"""Configuration settings for the Turkish Author RAG Agent."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
VECTORDB_DIR = PROJECT_ROOT / "vectordb"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Ensure directories exist
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
VECTORDB_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# LLM settings
OLLAMA_MODEL = "qwen2.5:7b"  # Better multilingual/Turkish support than llama3.1
OLLAMA_BASE_URL = "http://localhost:11434"

# Embedding settings
# Options: "intfloat/multilingual-e5-small" (fast), "intfloat/multilingual-e5-base" (better quality)
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"

# Chunking settings - LARGER chunks preserve more context
CHUNK_SIZE = 2000  # characters (was 500 - too small for meaningful context)
CHUNK_OVERLAP = 800  # characters (was 50 - more overlap helps continuity)

# Retrieval settings - GET MORE CANDIDATES
TOP_K_RETRIEVAL = 10  # initial candidates before reranking (was 5)
TOP_K_RERANK = 5  # final results after reranking (was 3)

# Reranker model - multilingual for better Turkish support
RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

# Author name (customize this)
AUTHOR_NAME = "Muzaffer Ozak"  # Sufi teacher and author

# Email settings (optional - for real email sending)
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
SMTP_USERNAME = ""  # Set via environment variable
SMTP_PASSWORD = ""  # Set via environment variable
DEFAULT_EMAIL_TO = ""  # Default recipient

# Calendar settings
DEFAULT_CALENDAR_DURATION_HOURS = 1
