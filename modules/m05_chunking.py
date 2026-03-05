"""
Module 3 — Chunking Strategies (all strategies + comparison dashboard)
"""
import gradio as gr
from utils.ui_components import theory_card, code_card, error_md
from utils.llm_factory import get_embeddings, validate_config

THEORY = """
## ✂️ Chunking Strategies for RAG

### Why Chunking Matters
- LLMs have a **limited context window** — you cannot feed an entire book.
- Retrieval quality depends directly on chunk quality: too large → noisy context; too small → missing context.
- The **right strategy depends on document type, query type, and retrieval architecture**.

---

### 🏗️ Strategy Overview

#### 1. Fixed-Size Chunking
```
"This is a long document with many sentences. It covers topics..."
 ←────────── chunk 1 (500 chars) ──────────→←── chunk 2 (500 chars) ──→
```
- Split every N characters or tokens regardless of sentence boundaries.
- **Pros**: fast, predictable, no embedding needed.
- **Cons**: splits mid-sentence; breaks semantic units.
- **Use when**: uniform documents, speed is critical, latency-sensitive.

#### 2. Recursive Character Splitting
```
Separators tried in order: ["\n\n", "\n", ". ", " ", ""]
→ Preserves paragraphs → sentences → words → characters
```
- **Pros**: respects natural language structure; still fast.
- **Cons**: separator-dependent; may still split mid-concept.
- **Use when**: general-purpose, default choice for most RAG pipelines.

#### 3. Semantic Chunking
```
Embed each sentence → compute cosine distance between consecutive sentences
→ Split where distance > threshold (semantic boundary detected)
```
- **Pros**: splits on meaning, not arbitrary positions; context-aware.
- **Cons**: requires embedding pass (slower + costs tokens); threshold tuning needed.
- **Use when**: scientific papers, legal docs, nuanced reasoning required.

#### 4. Document-Aware Chunking
- **Markdown splitter**: splits on `#`, `##`, `###` headings.
- **HTML splitter**: splits on `<h1>`, `<h2>`, `<p>` tags.
- **Code splitter**: respects function/class boundaries.
- **Pros**: preserves logical document structure.
- **Cons**: document-type specific — needs correct loader.
- **Use when**: structured docs (wikis, code repos, MDX).

#### 5. Hierarchical / Agentic Chunking
```
Level 0 (parent):  Full section summary   ← stored, not retrieved directly
Level 1 (child):   Detailed paragraphs    ← retrieved by vector search
                    ↑ retrieve child, expand to parent for context window
```
- **Pros**: precision of small chunks + context richness of large chunks.
- **Cons**: 2× storage; more complex retrieval logic.
- **Use when**: long documents, multi-hop reasoning, high-quality RAG.

---

### Chunking Parameter Guide
| Parameter | Typical Value | Effect |
|-----------|---------------|--------|
| `chunk_size` | 300–1000 tokens | Larger → more context, higher noise |
| `chunk_overlap` | 50–200 tokens | Prevents context loss at boundaries |
| `separators` | `["\\n\\n", "\\n", "."]` | Higher priority separators first |
| Semantic threshold | 75th percentile | Split at top 25% distance jumps |

---

### 🚀 Scalability Considerations
- **Parallel chunking**: process thousands of documents concurrently with `asyncio`.
- **Incremental chunking**: only re-chunk documents that have changed (hash-based).
- **Hybrid strategy**: use recursive splitter for speed + semantic post-processing for high-value docs.
- **Chunk size experimentation**: use RAGAS context precision metric to find optimal size for your corpus.
- **Overlap tradeoff**: more overlap → better context but more tokens → higher retrieval cost.
"""

CODE_EXAMPLE = '''
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    MarkdownTextSplitter,
)
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

text = "Your long document text here..."

# 1. Fixed-size
fixed = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks_fixed = fixed.create_documents([text])

# 2. Recursive (recommended default)
recursive = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\\n\\n", "\\n", ". ", " ", ""],
)
chunks_recursive = recursive.create_documents([text])

# 3. Markdown-aware
md_splitter = MarkdownTextSplitter(chunk_size=500, chunk_overlap=50)
chunks_md = md_splitter.create_documents([text])

# 4. Semantic chunking (requires embeddings)
embs = OpenAIEmbeddings()
semantic = SemanticChunker(embs, breakpoint_threshold_type="percentile")
chunks_semantic = semantic.create_documents([text])

# 5. Parent-Document Retriever (hierarchical)
from langchain.retrievers import ParentDocumentRetriever
from langchain_community.vectorstores import Chroma
from langchain.storage import InMemoryStore

child_splitter = RecursiveCharacterTextSplitter(chunk_size=400)
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
vectorstore = Chroma(embedding_function=embs)
docstore = InMemoryStore()

retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=docstore,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)
'''


def run_chunking_compare(text, chunk_size, overlap,
                         provider, model, api_key, base_url, temperature):
    if not text.strip():
        return "Please enter some text.", None

    try:
        from langchain_text_splitters import (
            CharacterTextSplitter,
            RecursiveCharacterTextSplitter,
            MarkdownTextSplitter,
        )
        from langchain_core.documents import Document
        import plotly.graph_objects as go

        doc = [Document(page_content=text)]

        strategies = {
            "Fixed-Size": CharacterTextSplitter(
                chunk_size=chunk_size, chunk_overlap=overlap, separator=" "),
            "Recursive": RecursiveCharacterTextSplitter(
                chunk_size=chunk_size, chunk_overlap=overlap),
            "Markdown-Aware": MarkdownTextSplitter(
                chunk_size=chunk_size, chunk_overlap=overlap),
        }

        results = {}
        for name, splitter in strategies.items():
            chunks = splitter.split_documents(doc)
            sizes = [len(c.page_content) for c in chunks]
            results[name] = {
                "count": len(chunks),
                "avg":   round(sum(sizes) / len(sizes)) if sizes else 0,
                "min":   min(sizes) if sizes else 0,
                "max":   max(sizes) if sizes else 0,
                "chunks": chunks[:3],
            }

        # Summary markdown
        md = "### 📊 Strategy Comparison\n\n"
        md += "| Strategy | Chunks | Avg Chars | Min | Max |\n"
        md += "|----------|--------|-----------|-----|-----|\n"
        for name, r in results.items():
            md += f"| **{name}** | {r['count']} | {r['avg']} | {r['min']} | {r['max']} |\n"

        md += "\n\n### 👀 Sample Chunks (first 3)\n\n"
        for name, r in results.items():
            md += f"**{name}:**\n"
            for i, c in enumerate(r["chunks"], 1):
                preview = c.page_content[:150].replace("\n", " ")
                md += f"- Chunk {i} ({len(c.page_content)} chars): _{preview}…_\n"
            md += "\n"

        # Plotly bar chart
        names = list(results.keys())
        counts = [r["count"] for r in results.values()]
        avgs   = [r["avg"]   for r in results.values()]

        fig = go.Figure()
        fig.add_bar(name="Chunk Count", x=names, y=counts, marker_color="#6366F1")
        fig.add_bar(name="Avg Chunk Size (chars)", x=names, y=avgs, marker_color="#F59E0B")
        fig.update_layout(
            barmode="group", title="Strategy Comparison",
            paper_bgcolor="#1e1e2e", plot_bgcolor="#1e1e2e",
            font_color="white", height=350,
        )
        return md, fig

    except Exception as e:
        return error_md(str(e)), None


def build_tab(model_components: dict):
    gr.Markdown("# ✂️ Chunking Strategies\n"
                "_The single most impactful RAG engineering decision._")
    theory_card(THEORY)
    code_card(CODE_EXAMPLE)

    gr.Markdown("---\n## 🎮 Chunking Comparison Dashboard")

    with gr.Row():
        with gr.Column(scale=1):
            input_text = gr.Textbox(
                label="Input Document",
                placeholder="Paste any text…",
                lines=12,
                value=(
                    "## Introduction to Machine Learning\n\n"
                    "Machine learning is a subset of artificial intelligence that enables "
                    "systems to learn from data. It has three main types: supervised, "
                    "unsupervised, and reinforcement learning.\n\n"
                    "### Supervised Learning\n\n"
                    "In supervised learning, the model is trained on labelled examples. "
                    "Common algorithms include linear regression, decision trees, and neural networks. "
                    "Applications include spam detection, image classification, and medical diagnosis.\n\n"
                    "### Unsupervised Learning\n\n"
                    "Unsupervised learning finds patterns in unlabelled data. "
                    "Clustering algorithms like K-Means group similar data points. "
                    "Dimensionality reduction techniques like PCA compress high-dimensional data."
                ),
            )
            with gr.Row():
                chunk_size_sl = gr.Slider(100, 1000, step=50, value=300,
                                          label="Chunk Size (chars)")
                overlap_sl    = gr.Slider(0, 200, step=10, value=50,
                                          label="Overlap (chars)")
            run_btn = gr.Button("▶ Compare Strategies", variant="primary")

        with gr.Column(scale=2):
            result_md  = gr.Markdown()
            result_fig = gr.Plot()

    run_btn.click(
        fn=run_chunking_compare,
        inputs=[
            input_text, chunk_size_sl, overlap_sl,
            model_components["provider"], model_components["model"],
            model_components["api_key"], model_components["base_url"],
            model_components["temperature"],
        ],
        outputs=[result_md, result_fig],
    )
