"""
Module 1.2 — Summarisation
"""
import gradio as gr
from utils.llm_factory import get_llm, validate_config
from utils.ui_components import theory_card, code_card, error_md

THEORY = """
## 📄 Text Summarisation

### What Is It?
- **Summarisation** condenses a long document into a shorter form while preserving key information.
- Two main paradigms:
  - **Extractive**: copies important sentences verbatim from the source.
  - **Abstractive**: re-writes ideas in new words — what LLMs do natively.
- A critical pre-processing step before RAG retrieval, report generation, and email triage.

---

### 🏗️ Summarisation Strategies

#### 1. Stuff (single-call)
```
Full Document ──────────────────────► LLM ──► Summary
```
- Works when document fits in context window.
- Fastest but limited by token limits.

#### 2. Map-Reduce (for long docs)
```
Chunk 1 ──► LLM ──► Summary 1 ──┐
Chunk 2 ──► LLM ──► Summary 2 ──┼──► LLM ──► Final Summary
Chunk 3 ──► LLM ──► Summary 3 ──┘
```
- Parallelisable; each chunk summarised independently.
- Risk: loss of cross-chunk context.

#### 3. Refine (sequential)
```
Chunk 1 ──► LLM ──► Draft 1
Draft 1 + Chunk 2 ──► LLM ──► Draft 2
Draft 2 + Chunk 3 ──► LLM ──► Final Summary
```
- Maintains context continuity; slower; not parallelisable.

---

### ⚙️ Output Modes
| Mode | Description | Use Case |
|------|-------------|----------|
| **Brief** | 1–2 sentence TL;DR | Email subject, Slack message |
| **Bullets** | 5–7 bullet points | Meeting notes, article digest |
| **Detailed** | Multi-paragraph | Executive report, legal review |
| **Custom** | User-defined template | Brand-specific comms |

---

### ✅ Pros & Cons
| **Pros** | **Cons** |
|----------|----------|
| Saves reading time at scale | May omit nuanced details |
| Language-agnostic with multilingual LLMs | Map-reduce can lose cross-chunk context |
| Can extract key entities alongside summary | Hallucinations possible in abstractive mode |
| Adjustable output format | Cost grows with document length |

---

### 🚀 Scalability Considerations
- **Async batching**: summarise 100 documents concurrently using `asyncio`.
- **Progressive summarisation**: update summary incrementally as new content arrives (e.g., live transcripts).
- **Caching**: cache summaries by document hash to avoid re-processing unchanged docs.
- **Chunking strategy**: use recursive splitter with 1000-token chunks + 100-token overlap for map-reduce.
- **Cost optimisation**: run first pass with cheap/fast model (Flash/Haiku), second pass with powerful model only if quality score is low.
"""

CODE_EXAMPLE = '''
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

llm   = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
chain = llm | StrOutputParser()

# ── Short doc: "stuff" strategy ───────────────────────────────────────────────
summary = chain.invoke([
    SystemMessage(content="Summarise the following text concisely."),
    HumanMessage(content="<your long text here>"),
])
print(summary)

# ── Long doc: "map_reduce" strategy ──────────────────────────────────────────
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = splitter.create_documents([long_text])

# Map step: summarise each chunk independently
map_summaries = []
for chunk in chunks:
    s = chain.invoke([
        SystemMessage(content="Summarise this text excerpt concisely."),
        HumanMessage(content=chunk.page_content),
    ])
    map_summaries.append(s)

# Reduce step: combine chunk summaries into final summary
final = chain.invoke([
    SystemMessage(content="Combine these summaries into one coherent summary."),
    HumanMessage(content="\\n\\n".join(map_summaries)),
])
print(final)

# ── Custom prompt with refine strategy ────────────────────────────────────────
current_summary = ""
for i, chunk in enumerate(chunks):
    if i == 0:
        current_summary = chain.invoke([
            SystemMessage(content="Summarise the following text as bullet points."),
            HumanMessage(content=chunk.page_content),
        ])
    else:
        current_summary = chain.invoke([
            SystemMessage(content=f"Existing summary:\\n{current_summary}\\n\\n"
                          "Refine it using the new context below. Keep bullet-point format."),
            HumanMessage(content=chunk.page_content),
        ])
print(current_summary)
'''


def run_summarisation(text, mode, strategy,
                      provider, model, api_key, base_url, temperature):
    config = {"provider": provider, "model": model, "api_key": api_key,
              "base_url": base_url, "temperature": temperature}
    ok, err = validate_config(config)
    if not ok:
        yield error_md(err)
        return
    if not text.strip():
        yield error_md("Please enter some text to summarise.")
        return

    MODE_PROMPTS = {
        "brief":    "Summarise the following text in 1–2 sentences only.",
        "bullets":  "Summarise the following text as 5–7 concise bullet points.",
        "detailed": "Write a detailed, multi-paragraph summary of the following text, preserving all key information.",
        "custom":   "Extract key facts, decisions, and action items from the following text.",
    }
    instruction = MODE_PROMPTS.get(mode, MODE_PROMPTS["bullets"])

    yield "*⏳ Summarising…*"

    try:
        from langchain_core.messages import SystemMessage, HumanMessage
        from langchain_core.output_parsers import StrOutputParser
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        llm = get_llm(config)
        chain = llm | StrOutputParser()

        if strategy == "stuff" or len(text) < 3000:
            messages = [
                SystemMessage(content=instruction),
                HumanMessage(content=text),
            ]
            yield chain.invoke(messages)

        elif strategy == "map_reduce":
            splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=150)
            chunks = splitter.create_documents([text])
            yield f"*⏳ Map step: summarising {len(chunks)} chunks…*"
            map_summaries = []
            for chunk in chunks:
                s = chain.invoke([
                    SystemMessage(content="Summarise this text excerpt concisely."),
                    HumanMessage(content=chunk.page_content),
                ])
                map_summaries.append(s)
            combined = "\n\n".join(map_summaries)
            yield "*⏳ Reduce step: combining summaries…*"
            yield chain.invoke([
                SystemMessage(content=instruction),
                HumanMessage(content=combined),
            ])

        else:  # refine
            splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=150)
            chunks = splitter.create_documents([text])
            current_summary = ""
            for i, chunk in enumerate(chunks):
                yield f"*⏳ Refine step {i + 1}/{len(chunks)}…*"
                if i == 0:
                    current_summary = chain.invoke([
                        SystemMessage(content=instruction),
                        HumanMessage(content=chunk.page_content),
                    ])
                else:
                    current_summary = chain.invoke([
                        SystemMessage(content=(
                            f"You have an existing summary:\n{current_summary}\n\n"
                            f"Refine it using the new context below. {instruction}"
                        )),
                        HumanMessage(content=chunk.page_content),
                    ])
            yield current_summary

    except Exception as e:
        yield error_md(str(e))


def build_tab(model_components: dict):
    gr.Markdown("# 📄 Summarisation\n"
                "_From TL;DR to executive reports — every mode and strategy._")
    theory_card(THEORY)
    code_card(CODE_EXAMPLE)

    gr.Markdown("---\n## 🎮 Interactive Demo")

    with gr.Row():
        with gr.Column(scale=1):
            input_text = gr.Textbox(
                label="Input Text",
                placeholder="Paste any article, email, or document here…",
                lines=12,
            )
            with gr.Row():
                mode_dd = gr.Dropdown(
                    label="Summary Mode",
                    choices=["brief", "bullets", "detailed", "custom"],
                    value="bullets",
                )
                strategy_dd = gr.Dropdown(
                    label="Strategy",
                    choices=["stuff", "map_reduce", "refine"],
                    value="stuff",
                    info="Use map_reduce/refine for very long documents",
                )
            run_btn = gr.Button("▶ Summarise", variant="primary")

        with gr.Column(scale=2):
            output_md = gr.Markdown(label="Summary")

    run_btn.click(
        fn=run_summarisation,
        inputs=[
            input_text, mode_dd, strategy_dd,
            model_components["provider"], model_components["model"],
            model_components["api_key"], model_components["base_url"],
            model_components["temperature"],
        ],
        outputs=[output_md],
    )
