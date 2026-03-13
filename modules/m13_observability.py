"""
Module 9 — Observability with Langfuse
"""
import gradio as gr
from utils.llm_factory import get_llm, validate_config
from utils.ui_components import theory_card, code_card, error_md

THEORY = """
## 🔭 Observability with Langfuse

### Why Observability Is Critical
- LLM applications are **non-deterministic** — the same input can produce different outputs.
- Without observability you're flying blind: you can't debug failures, track costs, or improve quality.
- **Langfuse** is the leading open-source LLM observability platform.

---

### 🏗️ Observability Components

#### Tracing
```
User Request
    │
    ▼
┌────────────────────────────────────────────────┐
│  Trace (root)                                   │
│  ├── Span: retriever (15ms)                     │
│  ├── Span: prompt construction (2ms)            │
│  └── Span: LLM call (820ms)                     │
│      ├── model: gpt-4o-mini                     │
│      ├── tokens: 412 prompt / 187 completion    │
│      └── cost: $0.00031                         │
└────────────────────────────────────────────────┘
```

#### Key Concepts
| Concept | Description |
|---------|-------------|
| **Trace** | Root container for one user request |
| **Span** | A single operation within a trace (LLM call, tool, retrieval) |
| **Generation** | A specific LLM call span with token counts and cost |
| **Score** | Quality evaluation attached to a trace (human or automated) |
| **Session** | Groups multiple traces for a single user conversation |
| **User** | Tag traces with user ID for per-user analytics |

---

### What Langfuse Tracks
- **Latency**: wall-clock time per span, p50/p95/p99 percentiles.
- **Token usage**: prompt + completion tokens per model per call.
- **Cost**: automatically computed from token counts × model pricing.
- **Error rate**: failed LLM calls, tool errors, timeouts.
- **Quality scores**: human feedback (thumbs up/down) or automated RAGAS scores.
- **Prompt versions**: track which prompt version is deployed; A/B compare.

---

### Integration Options
| Method | Description | Effort |
|--------|-------------|--------|
| **LangChain callback** | `CallbackHandler` wraps entire chain | ⭐ Minimal |
| **`@observe` decorator** | Decorator on Python functions | ⭐⭐ Low |
| **SDK manual** | `langfuse.trace()`, `span()`, `generation()` | ⭐⭐⭐ Full control |
| **OpenAI wrapper** | Drop-in replacement for `openai.ChatCompletion` | ⭐ Minimal |

---

### ✅ Pros & Cons
| **Pros** | **Cons** |
|----------|----------|
| Open-source (self-host or cloud) | Adds ~5ms overhead per trace |
| Works with all LangChain chains/agents | Requires Langfuse account / server |
| Real-time dashboard | PII in prompts needs scrubbing before logging |
| Cost tracking across providers | Storage costs for high-volume apps |
| Human feedback collection | —  |

---

### 🚀 Scalability Considerations
- **Async flushing**: Langfuse SDK batches trace uploads asynchronously — zero blocking.
- **Sampling**: log 100% of traces in dev; 10% in high-volume prod to control storage.
- **PII scrubbing**: pre-process prompts to mask emails/names before logging.
- **Self-hosting**: deploy Langfuse on Kubernetes for enterprise data residency requirements.
- **Alerting**: set threshold alerts (cost/day > $X, error rate > 5%) in Langfuse dashboards.
"""

CODE_EXAMPLE = '''
import os
from langfuse.callback import CallbackHandler
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ── Setup ─────────────────────────────────────────────────────────────────────
langfuse_handler = CallbackHandler(
    public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
    secret_key=os.environ["LANGFUSE_SECRET_KEY"],
    host=os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com"),
)

llm   = ChatOpenAI(model="gpt-4o-mini")
chain = ChatPromptTemplate.from_template("Answer: {q}") | llm | StrOutputParser()

# ── Instrument a chain ────────────────────────────────────────────────────────
response = chain.invoke(
    {"q": "What is the capital of Australia?"},
    config={"callbacks": [langfuse_handler]},   # ← one line to add observability
)
langfuse_handler.flush()                        # ensure all events are sent

# ── Manual SDK control ────────────────────────────────────────────────────────
from langfuse import Langfuse
lf = Langfuse()

trace = lf.trace(name="rag-query", user_id="user_123", session_id="session_456")
span  = trace.span(name="retriever")
# ... do retrieval ...
span.end()

gen = trace.generation(
    name="llm-call",
    model="gpt-4o-mini",
    input=[{"role": "user", "content": "What is RAG?"}],
    output="RAG stands for Retrieval-Augmented Generation...",
    usage={"prompt_tokens": 20, "completion_tokens": 50},
)
trace.score(name="quality", value=1.0, comment="Great answer")
lf.flush()

# ── @observe decorator ────────────────────────────────────────────────────────
from langfuse.decorators import observe

@observe(name="my-rag-pipeline")
def run_pipeline(query: str) -> str:
    # All LLM calls inside are automatically traced
    return chain.invoke({"q": query})
'''


def run_with_tracing(question, langfuse_pk, langfuse_sk, langfuse_host,
                     provider, model, api_key, base_url, temperature):
    config = {"provider": provider, "model": model, "api_key": api_key,
              "base_url": base_url, "temperature": temperature}
    ok, err = validate_config(config)
    if not ok:
        yield error_md(err), ""
        return
    if not question.strip():
        yield error_md("Enter a question."), ""
        return

    yield "*⏳ Running traced LLM call…*", ""

    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        import time

        llm   = get_llm(config)
        chain = ChatPromptTemplate.from_template("Answer this question: {q}") | llm | StrOutputParser()

        trace_info = "### 📊 Simulated Trace\n\n"
        trace_info += f"```\nTrace: question-answering\n"
        trace_info += f"├── Span: prompt-construction  [~2ms]\n"

        t0 = time.perf_counter()

        # Try Langfuse if credentials provided
        callbacks = []
        langfuse_enabled = False
        if langfuse_pk.strip() and langfuse_sk.strip():
            try:
                from langfuse.callback import CallbackHandler
                handler = CallbackHandler(
                    public_key=langfuse_pk,
                    secret_key=langfuse_sk,
                    host=langfuse_host or "https://cloud.langfuse.com",
                )
                callbacks.append(handler)
                langfuse_enabled = True
            except Exception:
                pass

        answer = chain.invoke({"q": question},
                              config={"callbacks": callbacks} if callbacks else {})

        if callbacks:
            try:
                callbacks[0].flush()
            except Exception:
                pass

        elapsed_ms = round((time.perf_counter() - t0) * 1000)

        trace_info += f"└── Span: LLM call           [{elapsed_ms}ms]\n"
        trace_info += f"    ├── model:  {model}\n"
        trace_info += f"    ├── latency: {elapsed_ms}ms\n"
        trace_info += f"    └── status: ✅ success\n```\n\n"

        if langfuse_enabled:
            trace_info += "✅ **Trace sent to Langfuse** — check your dashboard at the host URL.\n\n"
        else:
            trace_info += ("ℹ️ **Langfuse not connected** (credentials not provided). "
                           "The simulated trace above shows what would be logged.\n\n")

        trace_info += f"**💰 Estimated Cost** (gpt-4o-mini): ~$0.00002 per call\n\n"
        trace_info += f"**📈 Langfuse Dashboard** → Traces → View span waterfall"

        yield answer, trace_info

    except Exception as e:
        yield error_md(str(e)), ""


def build_tab(model_components: dict):
    gr.Markdown("# 🔭 Observability — Langfuse\n"
                "_Trace every LLM call, track cost, catch errors, measure quality._")
    theory_card(THEORY)
    code_card(CODE_EXAMPLE)

    gr.Markdown("---\n## 🎮 Traced LLM Call Demo")

    with gr.Accordion("🔑 Langfuse Credentials (optional)", open=False):
        with gr.Row():
            lf_pk   = gr.Textbox(label="Public Key",  placeholder="pk-lf-...", type="password")
            lf_sk   = gr.Textbox(label="Secret Key",  placeholder="sk-lf-...", type="password")
            lf_host = gr.Textbox(label="Host", value="https://cloud.langfuse.com")

    with gr.Row():
        with gr.Column(scale=1):
            q_in    = gr.Textbox(label="Question", lines=3,
                                  placeholder="Ask anything…")
            run_btn = gr.Button("▶ Run with Tracing", variant="primary")

        with gr.Column(scale=1):
            answer_md = gr.Markdown(label="LLM Answer")

        with gr.Column(scale=2):
            trace_md  = gr.Markdown(label="Trace Info")

    run_btn.click(
        fn=run_with_tracing,
        inputs=[
            q_in, lf_pk, lf_sk, lf_host,
            model_components["provider"], model_components["model"],
            model_components["api_key"], model_components["base_url"],
            model_components["temperature"],
        ],
        outputs=[answer_md, trace_md],
    )

    gr.Markdown("""
---
### 📚 Key Langfuse Concepts to Explore
- **Traces** → full conversation flows
- **Scores** → attach quality ratings to traces
- **Datasets** → benchmark your pipeline
- **Prompt Management** → version-controlled prompts
- **Cost Dashboard** → token spend per model per day
""")
