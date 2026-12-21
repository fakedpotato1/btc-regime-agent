"""Gemini models the app uses. Only the API key comes from the environment or the .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

os.environ.setdefault("HAYSTACK_TELEMETRY_ENABLED", "False")          # send no usage data

from haystack.components.generators.chat import FallbackChatGenerator  # noqa: E402
from haystack.utils import Secret  # noqa: E402
from haystack_integrations.components.generators.google_genai import GoogleGenAIChatGenerator  # noqa: E402

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
# Tried in this order; each must support tools and JSON replies. On the free tier each model has its own daily
# quota, reset at midnight Pacific time. Flash-Lite comes first because its quota is about 250 requests a day,
# against 20 for gemini-3.6-flash; the Flash models then cover for it when it is busy (503) or used up.
MODELS = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.1-flash-lite"]


class MissingKey(RuntimeError):
    pass


def make_llm(env_file: Path = ENV_FILE) -> FallbackChatGenerator:
    """Try each model in MODELS until one answers (rate limits, timeouts and outages move to the next)."""
    load_dotenv(env_file)
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        raise MissingKey("GEMINI_API_KEY is not set. Copy .env.example to .env and put your key after the = sign.")
    return FallbackChatGenerator([
        GoogleGenAIChatGenerator(api_key=Secret.from_env_var("GEMINI_API_KEY"), model=name,
                                 generation_kwargs={"temperature": 0.0}, timeout=20, max_retries=0)    # fail fast, next model
        for name in MODELS
    ])
