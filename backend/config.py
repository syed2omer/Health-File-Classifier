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
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

load_dotenv(BACKEND_DIR / ".env")
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
