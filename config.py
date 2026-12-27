"""All settings in one place. Secrets come from .env, never from source code."""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")

# Any OpenAI-compatible provider works (Gemini, Groq, OpenAI, ...)
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.8-flash")

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"   # free, runs locally, no API key
KB_DIR = BASE_DIR / "knowledge_base"
DATA_DIR = BASE_DIR / "data"
CACHE_FILE = BASE_DIR / "embeddings_cache.json"
MAX_TOOL_ROUNDS = 5
