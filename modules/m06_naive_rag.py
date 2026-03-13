"""
Module 4.1 — Naive RAG
"""
import gradio as gr
from utils.llm_factory import get_llm, get_embeddings, validate_config
from utils.ui_components import theory_card, code_card, error_md
from utils.document_utils import load_uploaded_file, load_text_as_doc, split_recursive, build_chroma_store

THEORY = """
## 📚 Naive RAG (Retrieval-Augmented Generation)

### What Is It?
- **RAG** grounds LLM responses in external, up-to-date knowledge.
- "Naive" RAG is the simplest form: no query rewriting, no reranking, no hybrid search.
- Three steps: **Index** → **Retrieve** → **Generate**.

---

### 🏗️ Architecture
```
                        ┌──────────────────────────────────┐
  INDEXING (offline)    │                                  │
  ────────────────      │  Document(s) → Chunks → Embed    │
                        │  → Store in Vector DB            │
                        └──────────────────────────────────┘

                        ┌──────────────────────────────────┐
  RETRIEVAL (online)    │                                  │
  ─────────────────     │  Query → Embed → kNN search      │
                        │  → Top-K chunks                  │
                        └──────────────────────────────────┘

                        ┌──────────────────────────────────┐
  GENERATION (online)   │                                  │
  ─────────────────     │  [Context chunks] + [Query]      │
                        │  → LLM → Answer                  │
                        └──────────────────────────────────┘
```

---

### Component Breakdown
| Component | Typical Choice | Notes |
|-----------|---------------|-------|
| Loader | PyPDF, TextLoader | Extracts raw text |
| Splitter | RecursiveCharacterTextSplitter | 500–1000 tokens |
| Embeddings | text-embedding-3-small, nomic-embed | Must match at query time |
| Vector store | ChromaDB (dev), Pinecone (prod) | Persistent or in-memory |
| Retriever | Top-K similarity | k=3–5 default |
| Prompt | RAG prompt template | Inject context + query |
| LLM | Any chat model | Generates final answer |

---

### ✅ Pros & Cons
| **Pros** | **Cons** |
|----------|----------|
| Simple to implement and reason about | Low precision on vague queries |
| Works for most straightforward Q&A | No query understanding / reformulation |
| No training required | Retrieves irrelevant chunks if embeddings weak |
| Easy to swap components | Context window may be exceeded with large k |
| Transparent — can show source chunks | Hallucinations if no relevant chunk found |

---

### 🚀 Scalability Considerations
- **Async indexing**: run embedding + indexing as a background job.
- **Incremental updates**: hash-based change detection — only re-index modified docs.
- **Namespace isolation**: separate index per tenant in Pinecone/Weaviate.
- **Retrieval k tuning**: start with k=4; measure context precision with RAGAS.
- **Production vector store**: migrate from ChromaDB → Pinecone/Qdrant at scale.
- **Latency**: embedding query latency ≈ 20–50ms; HNSW search ≈ 1–5ms.
"""

CODE_EXAMPLE = '''
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ── 1. Index ──────────────────────────────────────────────────────────────────
loader   = PyPDFLoader("document.pdf")
docs     = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks   = splitter.split_documents(docs)
embs     = OpenAIEmbeddings(model="text-embedding-3-small")
store    = Chroma.from_documents(chunks, embs, collection_name="rag_demo")

# ── 2. Retrieve ───────────────────────────────────────────────────────────────
retriever = store.as_retriever(search_kwargs={"k": 4})

# ── 3. Generate ───────────────────────────────────────────────────────────────
RAG_PROMPT = ChatPromptTemplate.from_template("""
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}
""")

llm   = ChatOpenAI(model="gpt-4o-mini")
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | RAG_PROMPT
    | llm
    | StrOutputParser()
)

answer = chain.invoke("What is the main topic of this document?")
print(answer)
'''

# Module-level cache for vector store (per session)
_rag_store = {}


def index_document(file_obj, text_fallback,
                   chunk_size, overlap,
                   provider, model, api_key, base_url, temperature):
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
        store  = build_chroma_store(chunks, embs, collection_name="naive_rag")
        _rag_store["store"] = store

        stats = (f"✅ Indexed **{len(docs)} page(s)** → **{len(chunks)} chunks** "
                 f"(size={chunk_size}, overlap={overlap}).\n\n"
                 f"Ready to answer questions!")
        return stats, gr.update(interactive=True)

    except Exception as e:
        return error_md(str(e)), gr.update(interactive=False)


def answer_question(question, k, show_sources,
                    provider, model, api_key, base_url, temperature):
    if "store" not in _rag_store:
        yield error_md("Index a document first.")
        return
    config = {"provider": provider, "model": model, "api_key": api_key,
              "base_url": base_url, "temperature": temperature}
    ok, err = validate_config(config)
    if not ok:
        yield error_md(err)
        return
    if not question.strip():
        yield error_md("Enter a question.")
        return

    yield "*⏳ Retrieving and generating answer…*"

    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.runnables import RunnablePassthrough
        from langchain_core.output_parsers import StrOutputParser

        RAG_PROMPT = ChatPromptTemplate.from_template(
            "Answer using ONLY the context below. "
            "If the answer is not in the context, say 'I don't know.'\n\n"
            "Context:\n{context}\n\nQuestion: {question}"
        )

        store     = _rag_store["store"]
        retriever = store.as_retriever(search_kwargs={"k": k})
        llm       = get_llm(config)
        chain     = (
            {"context": retriever, "question": RunnablePassthrough()}
            | RAG_PROMPT
            | llm
            | StrOutputParser()
        )
        answer = chain.invoke(question)

        if show_sources:
            docs_with_scores = store.similarity_search_with_score(question, k=k)
            answer += "\n\n---\n**📎 Sources:**\n"
            for doc, score in docs_with_scores:
                preview = doc.page_content[:150].replace("\n", " ")
                answer += f"- (score={score:.3f}) _{preview}…_\n"
        yield answer

    except Exception as e:
        yield error_md(str(e))


def build_tab(model_components: dict):
    gr.Markdown("# 📚 Naive RAG\n"
                "_Index, retrieve, generate — the essential RAG loop._")
    theory_card(THEORY)
    code_card(CODE_EXAMPLE)

    gr.Markdown("---\n## 🎮 Interactive RAG Demo")

    with gr.Tabs():
        with gr.Tab("Step 1 · Index Document"):
            with gr.Row():
                with gr.Column():
                    file_upload = gr.File(label="Upload PDF / DOCX / TXT",
                                          file_types=[".pdf", ".txt", ".docx", ".md"])
                    text_input  = gr.Textbox(label="…or paste text directly",
                                             lines=8, placeholder="Paste document text here…")
                    with gr.Row():
                        cs_sl = gr.Slider(100, 1500, step=50, value=500, label="Chunk Size")
                        ov_sl = gr.Slider(0, 300, step=25, value=50,  label="Overlap")
                    index_btn = gr.Button("📥 Index Document", variant="primary")
                with gr.Column():
                    index_status = gr.Markdown("*Upload or paste a document, then click Index.*")

        with gr.Tab("Step 2 · Ask Questions"):
            with gr.Row():
                with gr.Column(scale=1):
                    q_input  = gr.Textbox(label="Your Question", lines=3)
                    k_slider = gr.Slider(1, 10, step=1, value=4, label="Top-K Chunks")
                    show_src = gr.Checkbox(label="Show source chunks", value=True)
                    ask_btn  = gr.Button("❓ Ask", variant="primary", interactive=False)
                with gr.Column(scale=2):
                    answer_md = gr.Markdown()

    index_btn.click(
        fn=index_document,
        inputs=[
            file_upload, text_input, cs_sl, ov_sl,
            model_components["provider"], model_components["model"],
            model_components["api_key"], model_components["base_url"],
            model_components["temperature"],
        ],
        outputs=[index_status, ask_btn],
    )
    ask_btn.click(
        fn=answer_question,
        inputs=[
            q_input, k_slider, show_src,
            model_components["provider"], model_components["model"],
            model_components["api_key"], model_components["base_url"],
            model_components["temperature"],
        ],
        outputs=[answer_md],
    )
