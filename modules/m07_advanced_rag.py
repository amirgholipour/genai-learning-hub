"""
Module 4.2-4.5 — Advanced RAG (Hybrid Search, Reranking, Multi-Query, HyDE)
"""
import gradio as gr
from utils.llm_factory import get_llm, get_embeddings, validate_config
from utils.ui_components import theory_card, code_card, error_md
from utils.document_utils import load_text_as_doc, split_recursive, build_chroma_store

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
from langchain.retrievers import EnsembleRetriever, MultiQueryRetriever
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain.retrievers import ContextualCompressionRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm   = ChatOpenAI(model="gpt-4o-mini")
embs  = OpenAIEmbeddings()

# ── 1. Hybrid Search ──────────────────────────────────────────────────────────
bm25_retriever   = BM25Retriever.from_documents(chunks, k=10)
dense_retriever  = Chroma.from_documents(chunks, embs).as_retriever(search_kwargs={"k": 10})
hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, dense_retriever],
    weights=[0.5, 0.5],
)

# ── 2. Reranking ──────────────────────────────────────────────────────────────
reranker = CrossEncoderReranker(
    model=HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base"),
    top_n=5,
)
compressed = ContextualCompressionRetriever(
    base_compressor=reranker,
    base_retriever=hybrid_retriever,
)

# ── 3. Multi-Query RAG ────────────────────────────────────────────────────────
mq_retriever = MultiQueryRetriever.from_llm(
    retriever=dense_retriever,
    llm=llm,
)
docs = mq_retriever.invoke("What are transformer limitations?")

# ── 4. HyDE ──────────────────────────────────────────────────────────────────
hyde_prompt = ChatPromptTemplate.from_template(
    "Write a short paragraph that would answer this question: {question}"
)
hyde_chain = hyde_prompt | llm | StrOutputParser()
hypothetical = hyde_chain.invoke({"question": "What causes transformer bottlenecks?"})
docs_from_hyde = dense_retriever.invoke(hypothetical)  # embed the hypothetical, not the question
'''

_store_cache = {}


def _build_store(text, chunk_size, overlap, config):
    docs   = load_text_as_doc(text)
    chunks = split_recursive(docs, chunk_size=chunk_size, chunk_overlap=overlap)
    embs   = get_embeddings(config)
    store  = build_chroma_store(chunks, embs, collection_name="adv_rag")
    return store, chunks


def run_advanced_rag(text, question, technique, chunk_size, overlap, k,
                     provider, model, api_key, base_url, temperature):
    config = {"provider": provider, "model": model, "api_key": api_key,
              "base_url": base_url, "temperature": temperature}
    ok, err = validate_config(config)
    if not ok:
        return error_md(err)
    if not text.strip() or not question.strip():
        return error_md("Provide both document text and a question.")

    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.runnables import RunnablePassthrough
        from langchain_core.output_parsers import StrOutputParser

        store, chunks = _build_store(text, chunk_size, overlap, config)
        llm = get_llm(config)
        dense_retriever = store.as_retriever(search_kwargs={"k": k * 3})

        RAG_PROMPT = ChatPromptTemplate.from_template(
            "Answer using ONLY the context. If unknown say 'I don't know.'\n\n"
            "Context:\n{context}\n\nQuestion: {question}"
        )

        if technique == "naive":
            retriever = store.as_retriever(search_kwargs={"k": k})

        elif technique == "multi_query":
            from langchain.retrievers import MultiQueryRetriever
            retriever = MultiQueryRetriever.from_llm(retriever=dense_retriever, llm=llm)

        elif technique == "hyde":
            hyde_prompt = ChatPromptTemplate.from_template(
                "Write a short paragraph that would directly answer: {question}"
            )
            hyde_chain = hyde_prompt | llm | StrOutputParser()
            hypothetical = hyde_chain.invoke({"question": question})
            docs = store.similarity_search(hypothetical, k=k)
            context = "\n\n".join(d.page_content for d in docs)
            answer = (RAG_PROMPT | llm | StrOutputParser()).invoke(
                {"context": context, "question": question}
            )
            return f"**HyDE hypothetical answer used for retrieval:**\n\n> {hypothetical}\n\n---\n\n**Final Answer:**\n\n{answer}"

        elif technique == "hybrid":
            try:
                from langchain_community.retrievers import BM25Retriever
                from langchain.retrievers import EnsembleRetriever
                bm25 = BM25Retriever.from_documents(chunks, k=k * 2)
                retriever = EnsembleRetriever(
                    retrievers=[bm25, dense_retriever], weights=[0.5, 0.5]
                )
            except ImportError:
                retriever = dense_retriever

        else:
            retriever = dense_retriever

        chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | RAG_PROMPT
            | llm
            | StrOutputParser()
        )
        return chain.invoke(question)

    except Exception as e:
        return error_md(str(e))


def build_tab(model_components: dict):
    gr.Markdown("# 🚀 Advanced RAG\n"
                "_Hybrid search, reranking, multi-query, and HyDE — choose your technique._")
    theory_card(THEORY)
    code_card(CODE_EXAMPLE)

    gr.Markdown("---\n## 🎮 Advanced RAG Demo")

    with gr.Row():
        with gr.Column(scale=1):
            text_in = gr.Textbox(
                label="Document Text",
                lines=10,
                placeholder="Paste a document to query…",
            )
            q_in = gr.Textbox(label="Question", lines=2)
            technique_dd = gr.Dropdown(
                label="RAG Technique",
                choices=[
                    ("Naive (baseline)", "naive"),
                    ("Multi-Query", "multi_query"),
                    ("HyDE", "hyde"),
                    ("Hybrid BM25+Dense", "hybrid"),
                ],
                value="naive",
            )
            with gr.Row():
                cs_sl = gr.Slider(100, 1000, step=50, value=400, label="Chunk Size")
                ov_sl = gr.Slider(0, 200, step=25, value=50,  label="Overlap")
                k_sl  = gr.Slider(1, 10, step=1, value=4, label="Top-K")
            run_btn = gr.Button("▶ Run RAG", variant="primary")

        with gr.Column(scale=2):
            answer_md = gr.Markdown()

    run_btn.click(
        fn=run_advanced_rag,
        inputs=[
            text_in, q_in, technique_dd, cs_sl, ov_sl, k_sl,
            model_components["provider"], model_components["model"],
            model_components["api_key"], model_components["base_url"],
            model_components["temperature"],
        ],
        outputs=[answer_md],
    )
