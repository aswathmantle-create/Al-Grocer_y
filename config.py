"""
Gemini API Configuration.

Set these environment variables or create a .env file:
- GEMINI_API_KEY (required)
- GEMINI_MODEL (default: gemini-1.5-flash)
"""
import os

# Load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Gemini API settings
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def is_configured() -> bool:
    """Check if Gemini API is properly configured."""
    return bool(GEMINI_API_KEY)


def get_config() -> dict:
    """Return current configuration (without exposing full API key)."""
    return {
        "model": GEMINI_MODEL,
        "api_key_set": bool(GEMINI_API_KEY),
        "api_key_preview": f"{GEMINI_API_KEY[:12]}..." if len(GEMINI_API_KEY) > 12 else "***",
    }
