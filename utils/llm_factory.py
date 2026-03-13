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

# Module-level singleton — loaded once, reused forever (no re-download on every call)
_embeddings_instance: Any = None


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
    Return a LangChain embeddings model (singleton — loaded only once per process).
    Uses sentence-transformers/all-MiniLM-L6-v2 (local HuggingFace) for ALL providers.
    No API key needed — runs entirely on CPU.
    The model is downloaded once to ~/.cache/huggingface/hub/ and reused on
    subsequent calls; it is never re-downloaded unless the cache is cleared.

    NOTE: Alibaba-NLP/gte-multilingual-base requires trust_remote_code=True and
    its custom C extensions crash on Python 3.14 with "index out of bounds".
    all-MiniLM-L6-v2 is the most battle-tested sentence-transformer model —
    ~80 MB, no custom code, works on every Python version.
    """
    global _embeddings_instance
    if _embeddings_instance is not None:
        return _embeddings_instance

    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        try:
            from langchain_community.embeddings import HuggingFaceEmbeddings
        except ImportError:
            raise ImportError(
                "HuggingFace embeddings package missing. "
                "Run: pip install langchain-huggingface sentence-transformers"
            )

    _embeddings_instance = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return _embeddings_instance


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
