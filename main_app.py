"""
GenAI Learning Hub — main application entry point.

Run:
    python main_app.py
    python main_app.py --port 7861 --share
    gradio main_app.py
"""

from __future__ import annotations

import gradio as gr

from config.settings import APP_TITLE, APP_VERSION, APP_DESCRIPTION, NAV_TREE, NAV_ACCENT
from utils.ui_components import model_selector_panel

# ── Import all module tab builders ────────────────────────────────────────────
from modules.m01_text_generation   import build_tab as tab_text_gen
from modules.m02_summarisation     import build_tab as tab_summarisation
from modules.m03_prompt_engineering import build_tab as tab_prompt_eng
from modules.m04_embeddings        import build_tab as tab_embeddings
from modules.m05_chunking          import build_tab as tab_chunking
from modules.m06_naive_rag         import build_tab as tab_naive_rag
from modules.m07_advanced_rag      import build_tab as tab_advanced_rag
from modules.m08_react_agent       import build_tab as tab_react_agent
from modules.m09_planning_agent    import build_tab as tab_planning_agent
from modules.m10_multi_agent       import build_tab as tab_multi_agent
from modules.m11_agentic_rag       import build_tab as tab_agentic_rag
from modules.m12_memory            import build_tab as tab_memory
from modules.m13_observability     import build_tab as tab_observability
from modules.m14_evaluation        import build_tab as tab_evaluation


# ── Navigation: NAV_TREE item id → panel index ────────────────────────────────
# Panel 0 = Home, Panels 1-14 = one per module file
NAV_MAP: dict[str, int] = {
    # Home
    "home":             0,
    # ── Module 1: Text Generation
    "text_gen":         1,
    # ── Module 2: Summarisation
    "summarisation":    2,
    # ── Module 3: Prompt Engineering
    "prompt_eng":       3,
    # ── Module 4: Embeddings (covers vector stores sub-item too)
    "embeddings":       4,
    "vector_stores":    4,
    # ── Module 5: Chunking (all chunking sub-items → same panel)
    "chunking_basic":   5,
    "chunking_semantic":5,
    "chunking_doc":     5,
    "chunking_hier":    5,
    "chunking_compare": 5,
    # ── Module 6: Naive RAG
    "naive_rag":        6,
    # ── Module 7: Advanced RAG (multi-query and HyDE are tabs within module)
    "advanced_rag":     7,
    "multiquery_rag":   7,
    "hyde_rag":         7,
    # ── Module 8: ReAct Agent (tool use is covered inside)
    "react_agent":      8,
    "tool_use":         8,
    # ── Module 9: Planning Agent (agent memory covered inside)
    "plan_agent":       9,
    "agent_memory":     9,
    # ── Module 10: Multi-Agent (all topologies in one module)
    "supervisor":       10,
    "hier_agents":      10,
    "collab_agents":    10,
    # ── Module 11: Agentic RAG (all 7 patterns in one module)
    "rag_router":       11,
    "qplan_rag":        11,
    "adaptive_rag":     11,
    "corrective_rag":   11,
    "selfreflect_rag":  11,
    "speculative_rag":  11,
    "selfroute_rag":    11,
    # ── Module 12: Memory Systems
    "buf_memory":       12,
    "vec_memory":       12,
    "entity_memory":    12,
    "sum_memory":       12,
    # ── Module 13: Observability — Langfuse
    "langfuse_trace":   13,
    "langfuse_cost":    13,
    # ── Module 14: Evaluation — RAGAS
    "ragas_metrics":    14,
    "ragas_eval":       14,
}

NUM_PANELS = 15   # indices 0 – 14


# ── CSS ───────────────────────────────────────────────────────────────────────
CSS = """
/* ═══════════════════ Global ═══════════════════ */
body, .gradio-container {
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
    background: #0d0d1a !important;
}
.gradio-container {
    max-width: 100% !important;
    padding: 0 !important;
    margin: 0 !important;
}
footer { display: none !important; }

/* ═══════════════════ Sidebar ═══════════════════ */
#sidebar {
    background: #12121f !important;
    border-right: 1px solid #252540 !important;
    min-height: 100vh !important;
    padding: 0 !important;
    overflow-y: auto !important;
}

/* App title banner */
#app-title-banner {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
    padding: 16px 14px 14px 14px;
    margin: 0;
}
#app-title-banner h2 {
    color: white !important;
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
    line-height: 1.3 !important;
}
#app-title-banner p {
    color: rgba(255,255,255,0.65) !important;
    font-size: 0.68rem !important;
    margin: 4px 0 0 0 !important;
}

/* Nav section header labels */
.nav-section-label {
    color: #6b7280 !important;
    font-size: 0.62rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
    padding: 10px 14px 3px 14px !important;
    margin: 0 !important;
    display: block;
}

/* Nav buttons */
.nav-btn {
    display: block !important;
    width: 100% !important;
    text-align: left !important;
    padding: 7px 14px 7px 26px !important;
    font-size: 0.8rem !important;
    font-weight: 400 !important;
    color: #9ca3af !important;
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    cursor: pointer !important;
    transition: background 0.12s, color 0.12s, border-left 0.12s !important;
    border-left: 3px solid transparent !important;
    min-height: unset !important;
    line-height: 1.4 !important;
}
.nav-btn:hover {
    background: rgba(99,102,241,0.12) !important;
    color: #c4b5fd !important;
    border-left: 3px solid rgba(99,102,241,0.4) !important;
}

/* Home / top-level nav button */
.nav-btn-top {
    padding: 10px 14px !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    color: #e5e7eb !important;
    border-left: none !important;
}
.nav-btn-top:hover {
    background: rgba(99,102,241,0.18) !important;
    color: #a5b4fc !important;
}

/* Model config override */
#model-config-panel {
    background: #12121f !important;
    border-radius: 0 !important;
    border: none !important;
    border-bottom: 1px solid #252540 !important;
}
#model-config-panel label, #model-config-panel .label-wrap span {
    color: #d1d5db !important;
    font-size: 0.78rem !important;
}
#model-config-panel .wrap {
    background: #1e1e30 !important;
    border-color: #353560 !important;
}

/* ═══════════════════ Main content ═══════════════════ */
#main-content {
    background: #0f0f1e !important;
    min-height: 100vh !important;
    padding: 28px 36px 60px 36px !important;
    overflow-y: auto !important;
}

/* Panel fade-in */
.content-panel { animation: fadeIn 0.18s ease-in; }
@keyframes fadeIn { from { opacity: 0; transform: translateY(4px); }
                    to   { opacity: 1; transform: translateY(0); } }

/* ═══════════════════ Home page ═══════════════════ */
#home-hero {
    background: linear-gradient(135deg, #1e1b4b 0%, #1a1a2e 100%);
    border: 1px solid #312e81;
    border-radius: 16px;
    padding: 36px 40px;
    margin-bottom: 32px;
}

/* Module card grid */
.module-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
    gap: 16px;
    margin-top: 24px;
}
.module-card {
    background: #1e1e2e;
    border: 1px solid #2d2d4e;
    border-radius: 12px;
    padding: 20px 16px;
    cursor: pointer;
    transition: border-color 0.2s, transform 0.15s, background 0.2s;
}
.module-card:hover {
    border-color: #6366f1;
    transform: translateY(-3px);
    background: #252540;
}
.module-card .icon { font-size: 2rem; margin-bottom: 10px; display: block; }
.module-card .title {
    color: #e5e7eb;
    font-size: 0.9rem;
    font-weight: 600;
    margin-bottom: 6px;
}
.module-card .desc {
    color: #9ca3af;
    font-size: 0.75rem;
    line-height: 1.5;
}

/* ═══════════════════ Separator ═══════════════════ */
.sidebar-sep {
    border: none;
    border-top: 1px solid #252540;
    margin: 6px 0;
}

/* ═══════════════════ Misc fixes ═══════════════════ */
.gr-accordion { background: #1a1a2e !important; }
.gr-markdown h1 { color: #e5e7eb !important; }
.gr-markdown h2 { color: #c4b5fd !important; }
.gr-markdown h3 { color: #93c5fd !important; }
"""


# ── Home page markdown ────────────────────────────────────────────────────────
HOME_MD = f"""\
# 🧠 GenAI Learning Hub &nbsp; `v{APP_VERSION}`

> **{APP_DESCRIPTION}**

---

## 🗺️ Course Map

| # | Module | What You'll Learn |
|---|--------|-------------------|
| 1️⃣ | **Foundations of GenAI** | Text generation, summarisation, prompt engineering (zero-shot, few-shot, CoT) |
| 2️⃣ | **Embeddings & Vector Search** | Embedding models, cosine similarity, vector DB comparison |
| 3️⃣ | **Chunking Strategies** | Fixed, recursive, semantic, markdown-aware & hierarchical chunking |
| 4️⃣ | **RAG Pipeline** | Naive RAG → Hybrid BM25+Dense, Multi-Query, HyDE, contextual compression |
| 5️⃣ | **Single Agent** | ReAct loop, tool use, plan-and-execute, agent memory |
| 6️⃣ | **Multi-Agent Systems** | Supervisor, hierarchical, debate, parallel analysis patterns |
| 7️⃣ | **Agentic RAG** | All 7 variants: Router, Query Planning, Adaptive, CRAG, Self-Reflective, Speculative, Self-Route |
| 8️⃣ | **Memory Systems** | Buffer, window, entity, summary, vector store memory |
| 9️⃣ | **Observability — Langfuse** | Tracing, cost tracking, scoring, CI/CD regression alerts |
| 🔟 | **Evaluation — RAGAS** | Faithfulness, Answer Relevancy, Context Precision, Context Recall |

---

## 🚀 Quick Start

1. **Configure your model** — pick a provider and paste your API key in the **⚙️ Model Configuration** panel on the left
2. **Navigate** — click any topic in the left sidebar
3. **Learn** — read the collapsible **📖 Theory & Architecture** section
4. **Code** — study the **💻 LangChain Code** snippet
5. **Experiment** — run the interactive demo with your own inputs

---

## 🔌 Supported Providers

| Provider | Best Models | Notes |
|----------|------------|-------|
| 🟠 **Anthropic Claude** | claude-3-5-sonnet, claude-3-5-haiku | No native embeddings → HuggingFace fallback |
| 🟢 **OpenAI** | gpt-4o, gpt-4o-mini | text-embedding-3-small for vector search |
| 🔵 **Google Gemini** | gemini-2.0-flash, gemini-1.5-pro | text-embedding-004 for vector search |
| 🟣 **Ollama (Local)** | llama3.2, mistral, phi3, qwen2.5 | 100% local — nomic-embed-text for embeddings |

---

## 🏗️ Architecture Overview

```
User ──► Gradio UI (main_app.py)
              │
              ├── Sidebar: Provider / Model / API Key / Temperature
              │
              └── Content Panel (one per module)
                      │
                      ├── Theory Card (collapsible markdown)
                      ├── Code Card (collapsible LangChain snippet)
                      └── Interactive Demo
                              │
                              └── LLM Factory ──► Anthropic │ OpenAI │ Google │ Ollama
                                      │
                                      └── LangChain Chains / Agents / RAG pipelines
```

---

*← Select any topic from the left navigation to begin your journey*
"""


# ── Application builder ───────────────────────────────────────────────────────
_THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.purple,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui"],
)


def build_app() -> gr.Blocks:
    with gr.Blocks(title=APP_TITLE) as demo:

        # ════════════════════════════════════════════════════════════════════
        # OUTER LAYOUT: narrow sidebar + wide content area
        # ════════════════════════════════════════════════════════════════════
        with gr.Row(equal_height=False, variant="panel"):

            # ────────────────────────────────────────────────────────────────
            # SIDEBAR  (scale=1 ≈ 260 px)
            # ────────────────────────────────────────────────────────────────
            with gr.Column(scale=1, min_width=260, elem_id="sidebar"):

                # App title banner
                gr.HTML(f"""
                <div id="app-title-banner">
                  <h2>🧠 GenAI Learning Hub</h2>
                  <p>v{APP_VERSION} &nbsp;·&nbsp; LangChain &nbsp;·&nbsp; Platform Agnostic</p>
                </div>
                """)

                # Model configuration panel
                with gr.Group(elem_id="model-config-panel"):
                    model_components = model_selector_panel()

                # Divider
                gr.HTML("<hr class='sidebar-sep'>")

                # ── Navigation buttons ─────────────────────────────────────
                # Collect (button, target_panel_index) tuples for wiring later
                all_nav_buttons: list[tuple[gr.Button, int]] = []

                for section in NAV_TREE:
                    section_id    = section.get("id", "")
                    section_icon  = section.get("icon", "")
                    section_title = section.get("title", "")
                    items         = section.get("items", [])

                    if not items:
                        # ── Top-level item (e.g. Home) ─────────────────────
                        btn = gr.Button(
                            f"{section_icon}  {section_title}",
                            variant="secondary",
                            elem_classes=["nav-btn", "nav-btn-top"],
                            size="sm",
                        )
                        all_nav_buttons.append((btn, NAV_MAP.get(section_id, 0)))

                    else:
                        # ── Section header ─────────────────────────────────
                        gr.HTML(
                            f"<span class='nav-section-label'>"
                            f"{section_icon}&nbsp; {section_title}</span>"
                        )
                        # ── Sub-item buttons ───────────────────────────────
                        for item in items:
                            b = gr.Button(
                                f"› {item['label']}",
                                variant="secondary",
                                elem_classes=["nav-btn"],
                                size="sm",
                            )
                            all_nav_buttons.append((b, NAV_MAP.get(item["id"], 0)))

                        gr.HTML("<hr class='sidebar-sep'>")

                # Footer credit
                gr.HTML(
                    "<p style='color:#374151; font-size:0.62rem; text-align:center;"
                    " padding:12px 8px 20px 8px;'>"
                    "Built with ❤️ · LangChain + Gradio</p>"
                )

            # ────────────────────────────────────────────────────────────────
            # MAIN CONTENT AREA  (scale=4)
            # ────────────────────────────────────────────────────────────────
            with gr.Column(scale=4, elem_id="main-content"):

                panels: list[gr.Column] = []

                # ── Panel 0: Home (visible by default) ──────────────────────
                with gr.Column(visible=True, elem_classes=["content-panel"]) as p0:
                    gr.Markdown(HOME_MD)
                panels.append(p0)

                # ── Panel 1: Text Generation ────────────────────────────────
                with gr.Column(visible=False, elem_classes=["content-panel"]) as p1:
                    tab_text_gen(model_components)
                panels.append(p1)

                # ── Panel 2: Summarisation ──────────────────────────────────
                with gr.Column(visible=False, elem_classes=["content-panel"]) as p2:
                    tab_summarisation(model_components)
                panels.append(p2)

                # ── Panel 3: Prompt Engineering ─────────────────────────────
                with gr.Column(visible=False, elem_classes=["content-panel"]) as p3:
                    tab_prompt_eng(model_components)
                panels.append(p3)

                # ── Panel 4: Embeddings & Vector Search ─────────────────────
                with gr.Column(visible=False, elem_classes=["content-panel"]) as p4:
                    tab_embeddings(model_components)
                panels.append(p4)

                # ── Panel 5: Chunking Strategies ────────────────────────────
                with gr.Column(visible=False, elem_classes=["content-panel"]) as p5:
                    tab_chunking(model_components)
                panels.append(p5)

                # ── Panel 6: Naive RAG ──────────────────────────────────────
                with gr.Column(visible=False, elem_classes=["content-panel"]) as p6:
                    tab_naive_rag(model_components)
                panels.append(p6)

                # ── Panel 7: Advanced RAG ───────────────────────────────────
                with gr.Column(visible=False, elem_classes=["content-panel"]) as p7:
                    tab_advanced_rag(model_components)
                panels.append(p7)

                # ── Panel 8: ReAct Agent & Tool Use ────────────────────────
                with gr.Column(visible=False, elem_classes=["content-panel"]) as p8:
                    tab_react_agent(model_components)
                panels.append(p8)

                # ── Panel 9: Planning Agent ─────────────────────────────────
                with gr.Column(visible=False, elem_classes=["content-panel"]) as p9:
                    tab_planning_agent(model_components)
                panels.append(p9)

                # ── Panel 10: Multi-Agent Systems ───────────────────────────
                with gr.Column(visible=False, elem_classes=["content-panel"]) as p10:
                    tab_multi_agent(model_components)
                panels.append(p10)

                # ── Panel 11: Agentic RAG (all 7 patterns) ─────────────────
                with gr.Column(visible=False, elem_classes=["content-panel"]) as p11:
                    tab_agentic_rag(model_components)
                panels.append(p11)

                # ── Panel 12: Memory Systems ────────────────────────────────
                with gr.Column(visible=False, elem_classes=["content-panel"]) as p12:
                    tab_memory(model_components)
                panels.append(p12)

                # ── Panel 13: Observability — Langfuse ──────────────────────
                with gr.Column(visible=False, elem_classes=["content-panel"]) as p13:
                    tab_observability(model_components)
                panels.append(p13)

                # ── Panel 14: Evaluation — RAGAS ────────────────────────────
                with gr.Column(visible=False, elem_classes=["content-panel"]) as p14:
                    tab_evaluation(model_components)
                panels.append(p14)

        # ════════════════════════════════════════════════════════════════════
        # WIRE NAVIGATION
        # Each button click returns a list of gr.update(visible=True/False)
        # for all NUM_PANELS panels — only the target index becomes visible.
        # ════════════════════════════════════════════════════════════════════
        def _make_navigate(target: int):
            """Return a closure that shows only panel `target`."""
            def _navigate():
                return [
                    gr.update(visible=(i == target))
                    for i in range(NUM_PANELS)
                ]
            return _navigate

        for btn, panel_idx in all_nav_buttons:
            btn.click(
                fn=_make_navigate(panel_idx),
                inputs=[],
                outputs=panels,
                api_name=False,
            )

    return demo


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    import sys
    # Fix Windows console encoding so emoji in banner prints correctly
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description=f"{APP_TITLE} v{APP_VERSION}",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host",  default="0.0.0.0",
                        help="Server bind address")
    parser.add_argument("--port",  default=7860, type=int,
                        help="Server port")
    parser.add_argument("--share", action="store_true",
                        help="Create a public Gradio share link")
    parser.add_argument("--debug", action="store_true",
                        help="Enable Gradio debug mode")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  {APP_TITLE}  v{APP_VERSION}")
    print(f"  http://{args.host}:{args.port}")
    print(f"{'='*60}\n")

    app = build_app()
    app.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        debug=args.debug,
        show_error=True,
        theme=_THEME,
        css=CSS,
    )
