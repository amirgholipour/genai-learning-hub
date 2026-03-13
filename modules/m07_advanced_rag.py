"""
Module 4.2-4.5 — Advanced RAG (Hybrid Search, Reranking, Multi-Query, HyDE)
"""
import gradio as gr
from utils.llm_factory import get_llm, get_embeddings, validate_config
from utils.ui_components import theory_card, code_card, error_md
from utils.document_utils import load_uploaded_file, load_text_as_doc, split_recursive, build_chroma_store

THEORY = """
## 🚀 Advanced RAG Techniques

### Limitations of Naive RAG → What We're Fixing
| Problem | Naive Behaviour | Advanced Fix |
|---------|----------------|--------------|
| Keyword mismatch | Dense search misses exact terms | **Hybrid Search** (BM25 + Dense) |
| Irrelevant top chunks | Cosine sim ≠ relevance | **Reranking** (cross-encoder) |
| Single-query coverage | One embedding = one perspective | **Multi-Query** (N query variants) |
| Query-document mismatch | Query ≠ answer style | **HyDE** (hypothetical doc embedding) |
| Too much noise | All k chunks sent to LLM | **Contextual Compression** |

---

### 🏗️ Advanced RAG Pipeline

```
         Pre-Retrieval                  Retrieval              Post-Retrieval
┌──────────────────────┐   ┌────────────────────────────┐   ┌──────────────────┐
│  Query Analysis      │   │  Hybrid Search             │   │  Reranking       │
│  - Query rewriting   │──►│  BM25 (sparse) +           │──►│  Cross-encoder   │
│  - Multi-query gen   │   │  Dense (embedding)         │   │  score fusion    │
│  - HyDE              │   │  → RRF or linear blend     │   │                  │
└──────────────────────┘   └────────────────────────────┘   │  Compression     │
                                                            │  - Filter noise  │
                                                            │  - Extract spans │
                                                            └─────────┬────────┘
                                                                      │
                                                                    LLM
```

---

### Technique Details

#### Hybrid Search (BM25 + Dense)
- BM25 (bag-of-words) captures exact keyword matches that dense vectors miss.
- Dense vectors capture semantic similarity.
- **Reciprocal Rank Fusion (RRF)**: fuse ranked lists → RRF_score = Σ 1/(k + rank_i).
- Typical α: 0.5 BM25 + 0.5 dense.

#### Reranking (Cross-Encoder)
- **Bi-encoder** (used in retrieval): encode query and doc independently — fast.
- **Cross-encoder** (used in reranking): encode query+doc jointly — slower but much more accurate.
- Typical pipeline: retrieve top 50 → rerank → keep top 5.

#### Multi-Query RAG
- Generate N (typically 3–5) alternative phrasings of the query via LLM.
- Retrieve documents for each → union → deduplicate.
- Increases recall at a small cost increase.

#### HyDE (Hypothetical Document Embeddings)
- LLM generates a **hypothetical answer** to the query.
- Embed the hypothetical answer (not the query) and use it for retrieval.
- Works because the hypothetical answer lives in the same embedding space as real documents.

#### Contextual Compression
- Pass retrieved chunks through an LLM that extracts only the sentences relevant to the query.
- Reduces token usage and noise in the context window.

---

### ✅ Pros & Cons
| Technique | Pros | Cons |
|-----------|------|------|
| Hybrid | Best of sparse + dense | Needs BM25 index alongside vector store |
| Reranking | Large precision boost | +100–200ms latency; cross-encoder cost |
| Multi-Query | Higher recall | 3–5× more embeddings; LLM calls for variant gen |
| HyDE | Better for ambiguous queries | Hallucinated hypothetical can mislead retrieval |
| Compression | Smaller, cleaner context | Extra LLM call; may over-compress |

---

### 🚀 Scalability Considerations
- **Ensemble retriever**: combine BM25 + dense as a first-class LangChain retriever.
- **Async multi-query**: fire N retrievals concurrently with `asyncio.gather`.
- **Reranker model hosting**: deploy cross-encoder on GPU for < 50ms latency.
- **Cache HyDE results**: same query → same hypothetical answer (deterministic at temp=0).
- **Progressive retrieval**: start with fast retriever; invoke reranker only if confidence is low.
"""

CODE_EXAMPLE = '''
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm   = ChatOpenAI(model="gpt-4o-mini")
embs  = OpenAIEmbeddings()

# ── 1. Hybrid Search (BM25 + Dense with RRF) ────────────────────────────────
bm25_retriever  = BM25Retriever.from_documents(chunks, k=10)
dense_retriever = Chroma.from_documents(chunks, embs).as_retriever(search_kwargs={"k": 10})

# Reciprocal Rank Fusion: score = sum(1 / (60 + rank))
def rrf_fuse(bm25_docs, dense_docs, k=5):
    scores, doc_map = {}, {}
    for rank, doc in enumerate(bm25_docs):
        key = doc.page_content[:80]
        scores[key] = scores.get(key, 0) + 1.0 / (60 + rank)
        doc_map[key] = doc
    for rank, doc in enumerate(dense_docs):
        key = doc.page_content[:80]
        scores[key] = scores.get(key, 0) + 1.0 / (60 + rank)
        doc_map[key] = doc
    top = sorted(scores, key=scores.__getitem__, reverse=True)[:k]
    return [doc_map[k] for k in top]

hybrid_docs = rrf_fuse(
    bm25_retriever.invoke("my query"),
    dense_retriever.invoke("my query"),
)

# ── 2. Multi-Query RAG ──────────────────────────────────────────────────────
mq_prompt = ChatPromptTemplate.from_template(
    "Generate 3 alternative phrasings of this question for retrieval. "
    "Return ONLY the questions, one per line.\\nQuestion: {question}"
)
variants_text = (mq_prompt | llm | StrOutputParser()).invoke({"question": "What are transformer limitations?"})
variants = [v.strip() for v in variants_text.strip().split("\\n") if v.strip()]

all_docs = []
seen = set()
for q in ["What are transformer limitations?"] + variants[:3]:
    for doc in dense_retriever.invoke(q):
        key = doc.page_content[:80]
        if key not in seen:
            seen.add(key)
            all_docs.append(doc)

# ── 3. HyDE (Hypothetical Document Embeddings) ──────────────────────────────
hyde_prompt = ChatPromptTemplate.from_template(
    "Write a short paragraph that would answer this question: {question}"
)
hyde_chain = hyde_prompt | llm | StrOutputParser()
hypothetical = hyde_chain.invoke({"question": "What causes transformer bottlenecks?"})
docs_from_hyde = dense_retriever.invoke(hypothetical)
'''

# Session-level cache: populated after indexing
# "store"  → FAISS vector store
# "chunks" → list[Document] (needed by BM25 hybrid technique)
_adv_rag_store: dict = {}


def index_document_adv(file_obj, text_fallback, chunk_size, overlap,
                       provider, model, api_key, base_url, temperature):
    """Index a document and cache the store. Returns (status_md, gr.update)."""
    config = {"provider": provider, "model": model, "api_key": api_key,
              "base_url": base_url, "temperature": temperature}
    ok, err = validate_config(config)
    if not ok:
        return error_md(err), gr.update(interactive=False)

    try:
        if file_obj is not None:
            docs = load_uploaded_file(file_obj.name)
        elif text_fallback.strip():
            docs = load_text_as_doc(text_fallback)
        else:
            return error_md("Upload a file or paste text."), gr.update(interactive=False)

        chunks = split_recursive(docs, chunk_size=chunk_size, chunk_overlap=overlap)
        embs   = get_embeddings(config)
        store  = build_chroma_store(chunks, embs, collection_name="adv_rag")

        _adv_rag_store["store"]  = store
        _adv_rag_store["chunks"] = chunks

        stats = (f"✅ Indexed **{len(docs)} page(s)** → **{len(chunks)} chunks** "
                 f"(size={chunk_size}, overlap={overlap}).\n\n"
                 f"Ready to run Advanced RAG!")
        return stats, gr.update(interactive=True)

    except Exception as e:
        return error_md(str(e)), gr.update(interactive=False)


def run_advanced_rag(question, technique, k,
                     provider, model, api_key, base_url, temperature):
    config = {"provider": provider, "model": model, "api_key": api_key,
              "base_url": base_url, "temperature": temperature}
    ok, err = validate_config(config)
    if not ok:
        yield error_md(err)
        return

    if "store" not in _adv_rag_store:
        yield error_md("Index a document first (Step 1 · Index Document).")
        return

    if not question.strip():
        yield error_md("Enter a question.")
        return

    yield "*⏳ Retrieving…*"

    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.runnables import RunnablePassthrough
        from langchain_core.output_parsers import StrOutputParser

        store  = _adv_rag_store["store"]
        chunks = _adv_rag_store["chunks"]

        llm = get_llm(config)
        dense_retriever = store.as_retriever(search_kwargs={"k": k * 3})

        RAG_PROMPT = ChatPromptTemplate.from_template(
            "Answer using ONLY the context. If unknown say 'I don't know.'\n\n"
            "Context:\n{context}\n\nQuestion: {question}"
        )

        if technique == "naive":
            retriever = store.as_retriever(search_kwargs={"k": k})
            chain = (
                {"context": retriever, "question": RunnablePassthrough()}
                | RAG_PROMPT | llm | StrOutputParser()
            )
            yield chain.invoke(question)

        elif technique == "multi_query":
            yield "*⏳ Generating query variants…*"
            mq_prompt = ChatPromptTemplate.from_template(
                "Generate 3 alternative phrasings of this question for document retrieval. "
                "Return ONLY the questions, one per line, no numbering or bullets.\n\nQuestion: {question}"
            )
            variants_text = (mq_prompt | llm | StrOutputParser()).invoke({"question": question})
            variants = [question] + [v.strip() for v in variants_text.strip().split("\n") if v.strip()][:3]

            seen = set()
            all_docs = []
            for q in variants:
                for doc in store.similarity_search(q, k=k):
                    key = doc.page_content[:80]
                    if key not in seen:
                        seen.add(key)
                        all_docs.append(doc)

            context = "\n\n".join(d.page_content for d in all_docs[:k * 2])
            yield (RAG_PROMPT | llm | StrOutputParser()).invoke({"context": context, "question": question})

        elif technique == "hyde":
            yield "*⏳ Generating hypothetical answer…*"
            hyde_prompt = ChatPromptTemplate.from_template(
                "Write a short paragraph that would directly answer: {question}"
            )
            hypothetical = (hyde_prompt | llm | StrOutputParser()).invoke({"question": question})
            docs = store.similarity_search(hypothetical, k=k)
            context = "\n\n".join(d.page_content for d in docs)
            answer = (RAG_PROMPT | llm | StrOutputParser()).invoke(
                {"context": context, "question": question}
            )
            yield f"**HyDE hypothetical answer used for retrieval:**\n\n> {hypothetical}\n\n---\n\n**Final Answer:**\n\n{answer}"

        elif technique == "hybrid":
            try:
                from langchain_community.retrievers import BM25Retriever
                bm25 = BM25Retriever.from_documents(chunks, k=k * 2)
                bm25_docs  = bm25.invoke(question)
                dense_docs = store.similarity_search(question, k=k * 2)

                # Manual RRF fusion: score = sum(1 / (60 + rank))
                scores: dict = {}
                doc_map: dict = {}
                for rank, doc in enumerate(bm25_docs):
                    key = doc.page_content[:80]
                    scores[key] = scores.get(key, 0) + 1.0 / (60 + rank)
                    doc_map[key] = doc
                for rank, doc in enumerate(dense_docs):
                    key = doc.page_content[:80]
                    scores[key] = scores.get(key, 0) + 1.0 / (60 + rank)
                    doc_map[key] = doc

                top_keys = sorted(scores, key=scores.__getitem__, reverse=True)[:k]
                docs = [doc_map[key] for key in top_keys]
                context = "\n\n".join(d.page_content for d in docs)
                yield (RAG_PROMPT | llm | StrOutputParser()).invoke({"context": context, "question": question})
            except Exception:
                retriever = dense_retriever
                chain = (
                    {"context": retriever, "question": RunnablePassthrough()}
                    | RAG_PROMPT | llm | StrOutputParser()
                )
                yield chain.invoke(question)

        else:
            retriever = dense_retriever
            chain = (
                {"context": retriever, "question": RunnablePassthrough()}
                | RAG_PROMPT | llm | StrOutputParser()
            )
            yield chain.invoke(question)

    except Exception as e:
        yield error_md(str(e))


def build_tab(model_components: dict):
    gr.Markdown("# 🚀 Advanced RAG\n"
                "_Hybrid search, reranking, multi-query, and HyDE — choose your technique._")
    theory_card(THEORY)
    code_card(CODE_EXAMPLE)

    gr.Markdown("---\n## 🎮 Advanced RAG Demo")

    with gr.Tabs():
        with gr.Tab("Step 1 · Index Document"):
            with gr.Row():
                with gr.Column():
                    file_upload = gr.File(
                        label="Upload PDF / DOCX / TXT",
                        file_types=[".pdf", ".txt", ".docx", ".md"],
                    )
                    text_input = gr.Textbox(
                        label="…or paste text directly",
                        lines=8,
                        placeholder="Paste document text here…",
                    )
                    with gr.Row():
                        cs_sl = gr.Slider(100, 1500, step=50, value=400, label="Chunk Size")
                        ov_sl = gr.Slider(0, 300,  step=25, value=50,  label="Overlap")
                    index_btn = gr.Button("📥 Index Document", variant="primary")
                with gr.Column():
                    index_status = gr.Markdown("*Upload or paste a document, then click Index.*")

        with gr.Tab("Step 2 · Run Advanced RAG"):
            with gr.Row():
                with gr.Column(scale=1):
                    q_input = gr.Textbox(label="Your Question", lines=3)
                    technique_dd = gr.Dropdown(
                        label="RAG Technique",
                        choices=[
                            ("Naive (baseline)",  "naive"),
                            ("Multi-Query",       "multi_query"),
                            ("HyDE",              "hyde"),
                            ("Hybrid BM25+Dense", "hybrid"),
                        ],
                        value="naive",
                    )
                    k_sl = gr.Slider(1, 10, step=1, value=4, label="Top-K Chunks")
                    run_btn = gr.Button("▶ Run Advanced RAG", variant="primary",
                                       interactive=False)
                with gr.Column(scale=2):
                    answer_md = gr.Markdown()

    index_btn.click(
        fn=index_document_adv,
        inputs=[
            file_upload, text_input, cs_sl, ov_sl,
            model_components["provider"], model_components["model"],
            model_components["api_key"], model_components["base_url"],
            model_components["temperature"],
        ],
        outputs=[index_status, run_btn],
    )

    run_btn.click(
        fn=run_advanced_rag,
        inputs=[
            q_input, technique_dd, k_sl,
            model_components["provider"], model_components["model"],
            model_components["api_key"], model_components["base_url"],
            model_components["temperature"],
        ],
        outputs=[answer_md],
    )
