"""Shared configuration for the local classifier backend."""
import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BACKEND_DIR / "storage"
MAX_FILE_BYTES = 20 * 1024 * 1024
ALLOWED_CATEGORIES = {
    "prescription", "lab", "imaging", "immunization", "vision",
    "allergies", "discharge", "insurance",
}
ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".txt"}
load_dotenv(BACKEND_DIR / ".env")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct")

STORAGE_DIR.mkdir(parents=True, exist_ok=True)
