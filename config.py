"""Application configuration and environment management."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
GENERATED_DIR = DATA_DIR / "generated"
DATABASE_DIR = DATA_DIR / "database"
UPLOADS_DIR = DATA_DIR / "uploads"
DOCS_DIR = DATA_DIR / "docs"
ASSETS_DIR = BASE_DIR / "assets"

DB_PATH = DATABASE_DIR / "ecommerce_analytics.db"
ENV_PATH = BASE_DIR / ".env"

# Ensure required directories exist
for _directory in (GENERATED_DIR, DATABASE_DIR, UPLOADS_DIR, DOCS_DIR, ASSETS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

# Load .env if present
load_dotenv(dotenv_path=ENV_PATH, override=False)

APP_TITLE = "Agentic AI-Powered Data Analytics Assistant"
DEFAULT_SEED = int(os.getenv("RANDOM_SEED", "42"))
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MAX_QUERY_ROWS = int(os.getenv("MAX_QUERY_ROWS", "500"))
QUERY_TIMEOUT_SECONDS = int(os.getenv("QUERY_TIMEOUT_SECONDS", "10"))
MAX_UPLOAD_SIZE_MB = 50
MAX_AGENT_RETRIES = 2

SYNTHETIC_TABLES = (
    "customers",
    "sellers",
    "products",
    "orders",
    "order_items",
    "payments",
)

QUALITY_TEST_TABLE = "dq_imperfect_orders"
QUALITY_TEST_CSV = GENERATED_DIR / "dq_imperfect_orders.csv"

INTERNAL_TABLE_PREFIX = "_app_"

SUPPORTED_GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
]


def get_gemini_api_key(override_key: str | None = None) -> str:
    """Return the configured Gemini API key without logging or exposing it."""
    if override_key and override_key.strip():
        return override_key.strip()
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    return os.getenv("GEMINI_API_KEY", "").strip()


def get_gemini_model(override_model: str | None = None) -> str:
    """Return the configured Gemini model name."""
    if override_model and override_model.strip():
        return override_model.strip()
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
