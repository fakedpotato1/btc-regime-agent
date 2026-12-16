"""Gemini settings, read from the environment or the project's .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

os.environ.setdefault("HAYSTACK_TELEMETRY_ENABLED", "False")          # send no usage data

from haystack.utils import Secret  # noqa: E402
from haystack_integrations.components.generators.google_genai import GoogleGenAIChatGenerator  # noqa: E402

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
DEFAULT_MODEL = "gemini-3.6-flash"


class MissingKey(RuntimeError):
    pass


def make_llm(env_file: Path = ENV_FILE) -> GoogleGenAIChatGenerator:
    load_dotenv(env_file)
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        raise MissingKey("GEMINI_API_KEY is not set. Copy .env.example to .env and put your key after the = sign.")
    return GoogleGenAIChatGenerator(
        api_key=Secret.from_env_var("GEMINI_API_KEY"),
        model=os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_MODEL,
        generation_kwargs={"temperature": 0.0},
        timeout=60, max_retries=2,
    )
