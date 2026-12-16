"""Gemini settings, read from the environment or the project's .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

os.environ.setdefault("HAYSTACK_TELEMETRY_ENABLED", "False")          # send no usage data

from haystack.components.generators.chat import FallbackChatGenerator  # noqa: E402
from haystack.utils import Secret  # noqa: E402
from haystack_integrations.components.generators.google_genai import GoogleGenAIChatGenerator  # noqa: E402

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
DEFAULT_MODEL = "gemini-3.6-flash"
DEFAULT_FALLBACK = "gemini-3.5-flash-lite"


class MissingKey(RuntimeError):
    pass


def make_llm(env_file: Path = ENV_FILE) -> FallbackChatGenerator:
    """The main Gemini model; if a request to it fails (rate limit, timeout, outage), the fallback model."""
    load_dotenv(env_file)
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        raise MissingKey("GEMINI_API_KEY is not set. Copy .env.example to .env and put your key after the = sign.")
    names = [os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_MODEL,
             os.environ.get("GEMINI_FALLBACK_MODEL", "").strip() or DEFAULT_FALLBACK]
    return FallbackChatGenerator([
        GoogleGenAIChatGenerator(api_key=Secret.from_env_var("GEMINI_API_KEY"), model=name,
                                 generation_kwargs={"temperature": 0.0}, timeout=30, max_retries=1)
        for name in dict.fromkeys(names)                             # the same name twice means no fallback
    ])
