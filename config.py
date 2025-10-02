import os
from dotenv import load_dotenv

# Load .env once when this module is imported
load_dotenv()

def _require(value: str | None, name: str) -> str:
    if not value:
        raise RuntimeError(f"Missing {name} env var")
    return value

def get_settings() -> dict:
    return {
        "SUPABASE_URL": _require(os.getenv("SUPABASE_URL"), "SUPABASE_URL"),
        "SUPABASE_SERVICE_KEY": _require(os.getenv("SUPABASE_SERVICE_KEY"), "SUPABASE_SERVICE_KEY"),
        "STORAGE_BUCKET": os.getenv("STORAGE_BUCKET", "ifa_docs"),
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
    }

settings = get_settings()
SUPABASE_URL = settings["SUPABASE_URL"]
SUPABASE_SERVICE_KEY = settings["SUPABASE_SERVICE_KEY"]
STORAGE_BUCKET = settings["STORAGE_BUCKET"]
OPENAI_API_KEY = settings["OPENAI_API_KEY"]
