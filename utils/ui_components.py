"""
Reusable Gradio UI building blocks shared across all modules.
"""
from __future__ import annotations
import gradio as gr
from config.settings import PROVIDERS


# ─────────────────────────────────────────────────────────────────────────────
# Global model-selector panel (placed in sidebar)
# ─────────────────────────────────────────────────────────────────────────────

def model_selector_panel() -> tuple[dict, list]:
    """
    Build the model-selector accordion that lives in the sidebar.

    Returns
    -------
    components : dict   Gradio components keyed by name
    outputs    : list   Ordered list used in .change() outputs
    """
    with gr.Accordion("⚙️ Model Configuration", open=True):
        provider_dd = gr.Dropdown(
            label="Provider",
            choices=[(v["label"], k) for k, v in PROVIDERS.items()],
            value="openai",
            interactive=True,
        )
        model_dd = gr.Dropdown(
            label="Model",
            choices=PROVIDERS["openai"]["models"],
            value=PROVIDERS["openai"]["default_model"],
            interactive=True,
        )
        api_key_tb = gr.Textbox(
            label="API Key",
            placeholder="sk-...",
            type="password",
            interactive=True,
        )
        base_url_tb = gr.Textbox(
            label="Ollama Base URL",
            value="http://localhost:11434",
            visible=False,
            interactive=True,
        )
        temperature_sl = gr.Slider(
            label="Temperature",
            minimum=0.0,
            maximum=1.5,
            step=0.05,
            value=0.7,
            interactive=True,
        )
        status_md = gr.Markdown("*Configure model above then start exploring.*")

    # ── Wire provider change → update model list + key label + base_url visibility
    def _on_provider_change(provider: str):
        info = PROVIDERS[provider]
        return (
            gr.Dropdown(choices=info["models"], value=info["default_model"]),
            gr.Textbox(label=info["key_label"], placeholder=info["key_placeholder"],
                       value=""),
            gr.Textbox(visible=info.get("needs_base_url", False)),
        )

    provider_dd.change(
        _on_provider_change,
        inputs=[provider_dd],
        outputs=[model_dd, api_key_tb, base_url_tb],
    )

    components = {
        "provider":    provider_dd,
        "model":       model_dd,
        "api_key":     api_key_tb,
        "base_url":    base_url_tb,
        "temperature": temperature_sl,
        "status":      status_md,
    }
    return components


def get_llm_config(provider, model, api_key, base_url, temperature) -> dict:
    """Assemble a config dict from individual widget values."""
    return {
        "provider":    provider,
        "model":       model,
        "api_key":     api_key,
        "base_url":    base_url,
        "temperature": temperature,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Theory card helper
# ─────────────────────────────────────────────────────────────────────────────

def theory_card(markdown_content: str, label: str = "📖 Theory & Architecture"):
    """Collapsible theory accordion with markdown content."""
    with gr.Accordion(label, open=False):
        gr.Markdown(markdown_content)


# ─────────────────────────────────────────────────────────────────────────────
# Code snippet helper
# ─────────────────────────────────────────────────────────────────────────────

def code_card(code: str, language: str = "python",
              label: str = "💻 LangChain Code"):
    """Collapsible code accordion."""
    with gr.Accordion(label, open=False):
        gr.Code(value=code, language=language, interactive=False)


# ─────────────────────────────────────────────────────────────────────────────
# Error banner
# ─────────────────────────────────────────────────────────────────────────────

def error_md(msg: str) -> str:
    return f"❌ **Error:** {msg}"


def info_md(msg: str) -> str:
    return f"ℹ️ {msg}"


def success_md(msg: str) -> str:
    return f"✅ {msg}"


# ─────────────────────────────────────────────────────────────────────────────
# Metric row helper (for evaluation dashboards)
# ─────────────────────────────────────────────────────────────────────────────

def metric_row(metrics: dict[str, float | str]):
    """Render a horizontal row of gr.Number / gr.Textbox metric tiles."""
    cols = st.columns(len(metrics)) if False else None   # placeholder
    with gr.Row():
        for label, value in metrics.items():
            gr.Textbox(
                label=label,
                value=str(value),
                interactive=False,
                max_lines=1,
            )
