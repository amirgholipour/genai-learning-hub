"""
LLM & Embeddings factory — platform-agnostic, supports:
  • Anthropic (Claude)
  • OpenAI (GPT-*)
  • Google (Gemini)
  • Ollama (local models)
"""
from __future__ import annotations
from typing import Any

from config.settings import PROVIDERS


# ─────────────────────────────────────────────────────────────────────────────
# LLM factory
# ─────────────────────────────────────────────────────────────────────────────

def get_llm(config: dict) -> Any:
    """
    Build and return a LangChain chat model from a config dict.

    Config keys:
        provider   : "anthropic" | "openai" | "google" | "ollama"
        model      : model name string
        api_key    : API key (empty string for Ollama)
        temperature: float 0-1
        base_url   : Ollama base URL (default http://localhost:11434)
    """
    provider    = config.get("provider", "openai")
    model       = config.get("model", PROVIDERS[provider]["default_model"])
    api_key     = config.get("api_key", "")
    temperature = float(config.get("temperature", 0.7))
    base_url    = config.get("base_url", "http://localhost:11434")

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=model,
            anthropic_api_key=api_key,
            temperature=temperature,
            max_tokens=4096,
        )

    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            openai_api_key=api_key,
            temperature=temperature,
        )

    elif provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=temperature,
            convert_system_message_to_human=True,
        )

    elif provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
        )

    else:
        raise ValueError(f"Unknown provider: {provider}")


# ─────────────────────────────────────────────────────────────────────────────
# Embeddings factory
# ─────────────────────────────────────────────────────────────────────────────

def get_embeddings(config: dict) -> Any:
    """
    Return a LangChain embeddings model.
    Falls back to sentence-transformers (local, no key) if provider cannot embed.
    """
    provider = config.get("provider", "openai")
    api_key  = config.get("api_key", "")
    base_url = config.get("base_url", "http://localhost:11434")

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=api_key,
        )

    elif provider == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=api_key,
        )

    elif provider == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(
            model="nomic-embed-text",
            base_url=base_url,
        )

    else:
        # Anthropic has no dedicated embedding API → use local sentence-transformers
        return _local_embeddings()


def _local_embeddings():
    """Free, local embeddings via sentence-transformers (no API key needed)."""
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
        )
    except ImportError:
        raise ImportError(
            "sentence-transformers is required for local embeddings. "
            "Run: pip install sentence-transformers"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Validation helper
# ─────────────────────────────────────────────────────────────────────────────

def validate_config(config: dict) -> tuple[bool, str]:
    """
    Returns (ok, error_message).
    Checks that provider + key are present. Does NOT make a live API call.
    """
    provider = config.get("provider", "")
    api_key  = config.get("api_key", "").strip()
    base_url = config.get("base_url", "").strip()

    if not provider:
        return False, "No provider selected."

    if provider == "ollama":
        if not base_url:
            return False, "Ollama base URL is required."
        return True, ""

    if not api_key:
        return False, f"API key required for {PROVIDERS[provider]['label']}."

    # Simple prefix validation
    prefixes = {
        "anthropic": "sk-ant-",
        "openai":    "sk-",
        "google":    "AIza",
    }
    expected = prefixes.get(provider, "")
    if expected and not api_key.startswith(expected):
        return (
            False,
            f"Key for {PROVIDERS[provider]['label']} should start with '{expected}'. "
            "Double-check your key.",
        )

    return True, ""
