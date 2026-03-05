"""
Global configuration constants for the GenAI Learning Hub.
"""
from __future__ import annotations

# ── Provider catalogue ────────────────────────────────────────────────────────
PROVIDERS: dict[str, dict] = {
    "anthropic": {
        "label": "Anthropic (Claude)",
        "models": [
            "claude-3-5-sonnet-20241022",
            "claude-3-5-haiku-20241022",
            "claude-3-opus-20240229",
            "claude-3-haiku-20240307",
        ],
        "default_model": "claude-3-5-sonnet-20241022",
        "key_label": "Anthropic API Key",
        "key_placeholder": "sk-ant-...",
        "needs_base_url": False,
        "embedding_model": None,          # uses OpenAI embeddings as fallback
        "color": "#D97757",
    },
    "openai": {
        "label": "OpenAI",
        "models": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"],
        "default_model": "gpt-4o-mini",
        "key_label": "OpenAI API Key",
        "key_placeholder": "sk-...",
        "needs_base_url": False,
        "embedding_model": "text-embedding-3-small",
        "color": "#10A37F",
    },
    "google": {
        "label": "Google (Gemini)",
        "models": [
            "gemini-3-flash-preview",
            "gemini-3.1-pro-preview",
            "gemini-3.1-flash-lite-preview",
            "gemini-flash-lite-latest",
        ],
        "default_model": "gemini-3-flash-preview",
        "key_label": "Google AI API Key",
        "key_placeholder": "AIza...",
        "needs_base_url": False,
        "embedding_model": "models/text-embedding-004",
        "color": "#4285F4",
    },
    "ollama": {
        "label": "Ollama (Local)",
        "models": [
            "llama3.2",
            "llama3.1",
            "mistral",
            "phi3",
            "qwen3.5:2b",
            "deepseek-r1",
            "gemma2",
        ],
        "default_model": "llama3.2",
        "key_label": "API Key (leave blank)",
        "key_placeholder": "not-required",
        "needs_base_url": True,
        "default_base_url": "http://localhost:11434",
        "embedding_model": "nomic-embed-text",
        "color": "#7C3AED",
    },
}

# ── Vector store settings ─────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = "./data/chroma_db"
FAISS_INDEX_DIR = "./data/faiss_indices"

# ── Langfuse settings ─────────────────────────────────────────────────────────
LANGFUSE_HOST_DEFAULT = "https://cloud.langfuse.com"

# ── App metadata ──────────────────────────────────────────────────────────────
APP_TITLE = "🧠 GenAI Learning Hub"
APP_DESCRIPTION = (
    "A hands-on, platform-agnostic learning platform covering everything "
    "from basic Generative AI to advanced Multi-Agent and Agentic RAG systems."
)
APP_VERSION = "1.0.0"

# ── UI ────────────────────────────────────────────────────────────────────────
SIDEBAR_WIDTH = 300   # pixels (hint only — Gradio uses scale)
NAV_ACCENT = "#6366F1"

# Module navigation tree (order matters for display)
NAV_TREE = [
    {
        "icon": "🏠",
        "title": "Home",
        "id": "home",
        "items": [],
    },
    {
        "icon": "1️⃣",
        "title": "Foundations of GenAI",
        "items": [
            {"label": "Text Generation",        "id": "text_gen"},
            {"label": "Summarisation",          "id": "summarisation"},
            {"label": "Prompt Engineering",     "id": "prompt_eng"},
        ],
    },
    {
        "icon": "2️⃣",
        "title": "Embeddings & Vector Search",
        "items": [
            {"label": "Text Embeddings",        "id": "embeddings"},
            {"label": "Vector Stores",          "id": "vector_stores"},
        ],
    },
    {
        "icon": "3️⃣",
        "title": "Chunking Strategies",
        "items": [
            {"label": "Fixed-Size & Recursive", "id": "chunking_basic"},
            {"label": "Semantic Chunking",      "id": "chunking_semantic"},
            {"label": "Document-Aware Chunking","id": "chunking_doc"},
            {"label": "Hierarchical Chunking",  "id": "chunking_hier"},
            {"label": "Chunking Comparison",    "id": "chunking_compare"},
        ],
    },
    {
        "icon": "4️⃣",
        "title": "RAG Pipeline",
        "items": [
            {"label": "Naive RAG",              "id": "naive_rag"},
            {"label": "Advanced RAG",           "id": "advanced_rag"},
            {"label": "Multi-Query RAG",        "id": "multiquery_rag"},
            {"label": "HyDE & Parent-Doc",      "id": "hyde_rag"},
        ],
    },
    {
        "icon": "5️⃣",
        "title": "Single Agent",
        "items": [
            {"label": "ReAct Agent",            "id": "react_agent"},
            {"label": "Tool Use",               "id": "tool_use"},
            {"label": "Planning Agent",         "id": "plan_agent"},
            {"label": "Agent Memory",           "id": "agent_memory"},
        ],
    },
    {
        "icon": "6️⃣",
        "title": "Multi-Agent Systems",
        "items": [
            {"label": "Supervisor Agent",       "id": "supervisor"},
            {"label": "Hierarchical Agents",    "id": "hier_agents"},
            {"label": "Collaborative Agents",   "id": "collab_agents"},
        ],
    },
    {
        "icon": "7️⃣",
        "title": "Agentic RAG",
        "items": [
            {"label": "RAG Router",             "id": "rag_router"},
            {"label": "Query Planning RAG",     "id": "qplan_rag"},
            {"label": "Adaptive RAG",           "id": "adaptive_rag"},
            {"label": "Corrective RAG (CRAG)",  "id": "corrective_rag"},
            {"label": "Self-Reflective RAG",    "id": "selfreflect_rag"},
            {"label": "Speculative RAG",        "id": "speculative_rag"},
            {"label": "Self-Route RAG",         "id": "selfroute_rag"},
        ],
    },
    {
        "icon": "8️⃣",
        "title": "Memory Systems",
        "items": [
            {"label": "Buffer Memory",          "id": "buf_memory"},
            {"label": "Vector Store Memory",    "id": "vec_memory"},
            {"label": "Entity Memory",          "id": "entity_memory"},
            {"label": "Summary Memory",         "id": "sum_memory"},
        ],
    },
    {
        "icon": "9️⃣",
        "title": "Observability — Langfuse",
        "items": [
            {"label": "Tracing & Monitoring",   "id": "langfuse_trace"},
            {"label": "Cost Tracking",          "id": "langfuse_cost"},
        ],
    },
    {
        "icon": "🔟",
        "title": "Evaluation — RAGAS",
        "items": [
            {"label": "RAG Metrics",            "id": "ragas_metrics"},
            {"label": "Run Evaluation",         "id": "ragas_eval"},
        ],
    },
]
