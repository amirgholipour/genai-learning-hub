"""
Module 7 — Agentic RAG (Router, Query Planning, Adaptive, CRAG, Self-Reflective,
                          Speculative, Self-Route)
"""
import gradio as gr
from utils.llm_factory import get_llm, get_embeddings, validate_config
from utils.ui_components import theory_card, code_card, error_md
from utils.document_utils import load_uploaded_file, load_text_as_doc, split_recursive, build_chroma_store

THEORY = """
## 🧠 Agentic RAG Systems

### Why Standard RAG Isn't Enough
- **Naive RAG** always retrieves, always uses the same strategy, never checks quality.
- **Agentic RAG** adds decision-making, self-correction, and adaptive routing to the pipeline.
- Result: higher accuracy, fewer hallucinations, better handling of edge cases.

---

### 🏗️ Agentic RAG Patterns

#### 1. RAG Router
```
Query ──► [LLM Router] ──► Direct LLM answer (simple factual)
                      ──► Standard RAG (document-grounded)
                      ──► Web Search (recent/external)
                      ──► SQL Query (structured data)
```
- Classifies the query type and routes to the best strategy.
- **Pros**: efficient — don't pay for retrieval when not needed.
- **Cons**: routing errors cascade; needs a strong classifier LLM.

#### 2. Query Planning RAG
```
Complex Query
    │
    ▼
[Planner LLM] → [sub-query 1] → retrieve → docs 1
              → [sub-query 2] → retrieve → docs 2  → [Synthesiser] → Answer
              → [sub-query 3] → retrieve → docs 3
```
- Decomposes multi-hop questions into atomic sub-queries.
- **Pros**: handles questions that require combining multiple sources.
- **Cons**: higher latency and cost.

#### 3. Adaptive RAG
```
Query → [Complexity Classifier]
          ├── "Simple" → No retrieval (direct LLM)
          ├── "Medium" → Standard RAG
          └── "Complex" → Iterative RAG + Web Search
```
- Dynamically chooses strategy based on query complexity.
- **Pros**: optimal cost-quality trade-off.
- **Cons**: classifier must be accurate; misclassification costly.

#### 4. Corrective RAG (CRAG)
```
Query → Retrieve → [Relevance Grader]
                    ├── "Relevant" → Generate answer
                    ├── "Ambiguous" → Refine query + web search fallback
                    └── "Irrelevant" → Web search + knowledge refinement → Generate
```
- Actively grades retrieved documents for relevance.
- Falls back to web search if local knowledge is insufficient.
- **Pros**: dramatically reduces hallucinations on unknown topics.

#### 5. Self-Reflective RAG (SELF-RAG)
```
Retrieve → Generate draft → [IS_REL grader] → [IS_GROUNDED grader] → [IS_USEFUL grader]
                               ↓ fail: re-retrieve        ↓ fail: regenerate       ↓ fail: regenerate
```
- Generates a draft answer and then critiques it on three dimensions:
  - **IS_REL**: Are retrieved docs relevant?
  - **IS_GROUNDED**: Is the answer grounded in the docs (no hallucination)?
  - **IS_USEFUL**: Does the answer actually help the user?
- **Pros**: catches hallucinations before they reach the user.

#### 6. Speculative RAG
```
Small drafter LLM (fast) → Draft answer
            ↓
Large verifier LLM (slow) → Verify + correct → Final answer
```
- Uses a small cheap model for drafting, large model only for verification.
- **Pros**: 3-5× cheaper than using large model for full generation.
- **Cons**: requires two models; draft quality affects verification.

#### 7. Self-Route Agentic RAG
```
Query → [LLM Self-Router] → "I can answer this without retrieval" → Direct answer
                          → "I need retrieval to answer this" → RAG pipeline
```
- The LLM itself decides at every turn whether retrieval is needed.
- Similar to router but the LLM judges its own confidence.
- **Pros**: most flexible; adapts to any query type.
- **Cons**: LLM over-confidence can skip needed retrieval.

---

### 🚀 Scalability Considerations
- **LangGraph** is the recommended production framework for all agentic RAG patterns (stateful, async, built-in retries).
- **Relevance grading caching**: cache (query, doc_hash) → relevance_score pairs.
- **Speculative RAG scaling**: run drafter on cheap GPU, verifier on premium API.
- **Parallel sub-queries** (Query Planning): use `asyncio.gather` for simultaneous retrieval.
- **Circuit breaker**: after N web-search fallbacks, return "I don't know" gracefully.
"""

CODE_EXAMPLE = '''
# ── CRAG with LangGraph ──────────────────────────────────────────────────────
from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

class CRAGState(TypedDict):
    query:     str
    documents: List[str]
    relevance: str
    answer:    str

def retrieve(state: CRAGState) -> CRAGState:
    docs = retriever.invoke(state["query"])  # your vector retriever
    return {"documents": [d.page_content for d in docs]}

def grade_relevance(state: CRAGState) -> CRAGState:
    grade_prompt = ChatPromptTemplate.from_template(
        "Are these documents relevant to the query? Reply 'yes' or 'no'.\\n"
        "Query: {query}\\nDocuments: {docs}"
    )
    grade = (grade_prompt | llm | StrOutputParser()).invoke({
        "query": state["query"],
        "docs":  "\\n".join(state["documents"][:2])
    })
    return {"relevance": "relevant" if "yes" in grade.lower() else "irrelevant"}

def route_after_grading(state: CRAGState) -> str:
    return "generate" if state["relevance"] == "relevant" else "web_search"

def web_search(state: CRAGState) -> CRAGState:
    # fallback: use DuckDuckGo or Tavily
    from langchain_community.tools import DuckDuckGoSearchRun
    results = DuckDuckGoSearchRun().run(state["query"])
    return {"documents": [results]}

def generate(state: CRAGState) -> CRAGState:
    gen_prompt = ChatPromptTemplate.from_template(
        "Answer using ONLY this context:\\n{context}\\n\\nQuestion: {query}"
    )
    answer = (gen_prompt | llm | StrOutputParser()).invoke({
        "context": "\\n".join(state["documents"]),
        "query": state["query"]
    })
    return {"answer": answer}

graph = StateGraph(CRAGState)
graph.add_node("retrieve",        retrieve)
graph.add_node("grade_relevance", grade_relevance)
graph.add_node("web_search",      web_search)
graph.add_node("generate",        generate)
graph.set_entry_point("retrieve")
graph.add_edge("retrieve",        "grade_relevance")
graph.add_conditional_edges("grade_relevance", route_after_grading,
                             {"generate": "generate", "web_search": "web_search"})
graph.add_edge("web_search",      "generate")
graph.add_edge("generate",        END)
crag_app = graph.compile()
result = crag_app.invoke({"query": "What is quantum entanglement?"})
'''

# Session-level cache for the indexed document (optional for most patterns)
# "store" → FAISS vector store (populated after Step 1 indexing)
_arag_store: dict = {}


def index_document_arag(file_obj, text_fallback, chunk_size, overlap,
                        provider, model, api_key, base_url, temperature):
    """Index a document and cache the FAISS store. Document is optional for most patterns."""
    config = {"provider": provider, "model": model, "api_key": api_key,
              "base_url": base_url, "temperature": temperature}
    ok, err = validate_config(config)
    if not ok:
        return error_md(err)

    # If both inputs are empty, clear any existing store
    if (file_obj is None) and (not text_fallback.strip()):
        _arag_store.pop("store", None)
        return ("ℹ️ No document provided — store cleared.\n\n"
                "Router, Query Planning, Self-Reflective, and Speculative patterns "
                "will use LLM knowledge only.\n\n"
                "**CRAG requires an indexed document.**")

    try:
        if file_obj is not None:
            docs = load_uploaded_file(file_obj.name)
        else:
            docs = load_text_as_doc(text_fallback)

        chunks = split_recursive(docs, chunk_size=chunk_size, chunk_overlap=overlap)
        embs   = get_embeddings(config)
        store  = build_chroma_store(chunks, embs, collection_name="arag")

        _arag_store["store"] = store

        return (f"✅ Indexed **{len(docs)} page(s)** → **{len(chunks)} chunks** "
                f"(size={chunk_size}, overlap={overlap}).\n\n"
                f"All 7 patterns are now active.")

    except Exception as e:
        return error_md(str(e))


def run_agentic_rag(question, pattern, k,
                    provider, model, api_key, base_url, temperature):
    config = {"provider": provider, "model": model, "api_key": api_key,
              "base_url": base_url, "temperature": temperature}
    ok, err = validate_config(config)
    if not ok:
        yield error_md(err)
        return
    if not question.strip():
        yield error_md("Enter a question.")
        return

    yield "*⏳ Processing…*"

    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        llm = get_llm({**config, "temperature": 0})

        def invoke(tmpl, **kw):
            return (ChatPromptTemplate.from_template(tmpl) | llm | StrOutputParser()).invoke(kw)

        RAG_PROMPT = "Answer using ONLY this context. If unknown say 'I don't know.'\n\nContext:\n{ctx}\n\nQuestion: {q}"

        has_store = "store" in _arag_store
        output = ""

        # ── Router ─────────────────────────────────────────────────────────────
        if pattern == "router":
            route = invoke(
                "Classify this query. Reply with exactly one word: 'direct', 'rag', or 'search'.\n\nQuery: {q}",
                q=question
            ).strip().lower()
            output += f"**🔀 Router Decision:** `{route}`\n\n---\n\n"

            if "direct" in route:
                output += "**Answer (Direct LLM, no retrieval):**\n\n"
                output += invoke("Answer concisely: {q}", q=question)
            elif has_store:
                store = _arag_store["store"]
                docs  = store.similarity_search(question, k=k)
                ctx   = "\n\n".join(d.page_content for d in docs)
                output += "**Answer (RAG):**\n\n"
                output += invoke(RAG_PROMPT, ctx=ctx, q=question)
            else:
                output += "**Answer (Direct LLM — no document indexed):**\n\n"
                output += invoke("Answer concisely: {q}", q=question)

        # ── Query Planning ─────────────────────────────────────────────────────
        elif pattern == "query_planning":
            sub_queries_raw = invoke(
                "Decompose this complex question into 2–4 simpler sub-questions. "
                "Output a numbered list only.\n\nQuestion: {q}",
                q=question
            )
            sub_queries = [l.strip() for l in sub_queries_raw.split("\n")
                           if l.strip() and l[0].isdigit()]
            output += f"**📋 Sub-Queries Generated:**\n{sub_queries_raw}\n\n---\n\n"

            if has_store:
                store   = _arag_store["store"]
                all_ctx = []
                for sq in sub_queries:
                    docs = store.similarity_search(sq, k=2)
                    all_ctx.extend([d.page_content for d in docs])
                ctx    = "\n\n".join(dict.fromkeys(all_ctx))
                output += "**Final Answer:**\n\n"
                output += invoke(RAG_PROMPT, ctx=ctx, q=question)
            else:
                answers = [invoke("Answer this sub-question: {q}", q=sq) for sq in sub_queries]
                output += "**Synthesised Answer (LLM knowledge):**\n\n"
                output += invoke(
                    "Synthesise these answers to answer the original question: {q}\n\nSub-answers: {a}",
                    q=question, a="\n".join(answers)
                )

        # ── Corrective RAG (CRAG) ──────────────────────────────────────────────
        elif pattern == "crag":
            if not has_store:
                yield error_md("CRAG requires an indexed document. Upload one in Step 1 · Index Document.")
                return

            store = _arag_store["store"]
            docs  = store.similarity_search(question, k=k)
            ctx   = "\n\n".join(d.page_content for d in docs)

            relevance = invoke(
                "Are these documents relevant to the question? Reply 'yes' or 'no'.\n\nQuestion: {q}\nDocuments: {d}",
                q=question, d=ctx[:500]
            ).strip().lower()
            output += f"**📊 Relevance Grade:** `{'RELEVANT ✅' if 'yes' in relevance else 'IRRELEVANT ❌'}`\n\n"

            if "yes" in relevance:
                output += "**Answer (from local documents):**\n\n"
                output += invoke(RAG_PROMPT, ctx=ctx, q=question)
            else:
                output += "**⚠️ Local docs irrelevant — falling back to LLM knowledge:**\n\n"
                output += invoke(
                    "Answer this question using your general knowledge. Acknowledge if uncertain.\n\n{q}",
                    q=question
                )

        # ── Self-Reflective RAG ────────────────────────────────────────────────
        elif pattern == "self_reflective":
            if has_store:
                store = _arag_store["store"]
                docs  = store.similarity_search(question, k=k)
                ctx   = "\n\n".join(d.page_content for d in docs)
            else:
                ctx = "No document indexed."

            draft = invoke(RAG_PROMPT, ctx=ctx, q=question)
            output += f"**📝 Draft Answer:**\n\n{draft}\n\n---\n\n"

            grounded = invoke(
                "Is this answer grounded in the context (no hallucination)? Reply 'yes' or 'no' with reason.\n\n"
                "Context: {ctx}\nAnswer: {a}", ctx=ctx[:500], a=draft
            )
            output += f"**🔍 Grounding Check:** {grounded}\n\n---\n\n"

            if "no" in grounded.lower()[:20]:
                revised = invoke(
                    "Revise this answer to be strictly grounded in the context. "
                    "Say 'I don't know' if context is insufficient.\n\nContext: {ctx}\nQuestion: {q}",
                    ctx=ctx, q=question
                )
                output += f"**✅ Revised Answer:**\n\n{revised}"
            else:
                output += f"**✅ Final Answer (passed grounding check):**\n\n{draft}"

        # ── Speculative RAG ────────────────────────────────────────────────────
        elif pattern == "speculative":
            if has_store:
                store = _arag_store["store"]
                docs  = store.similarity_search(question, k=k)
                ctx   = "\n\n".join(d.page_content for d in docs)
            else:
                ctx = "No document indexed."

            # Drafter (fast/cheap prompt)
            draft = invoke(
                "DRAFT: Answer this quickly in 2–3 sentences.\n\nContext: {ctx}\nQuestion: {q}",
                ctx=ctx, q=question
            )
            output += f"**✏️ Drafter (fast) output:**\n\n{draft}\n\n---\n\n"

            # Verifier (more careful)
            verified = invoke(
                "VERIFY: Review this draft and produce a final, accurate, well-structured answer. "
                "Correct any errors.\n\nContext: {ctx}\nDraft: {d}\nQuestion: {q}",
                ctx=ctx, d=draft, q=question
            )
            output += f"**✅ Verifier (careful) output:**\n\n{verified}"

        # ── Adaptive RAG ───────────────────────────────────────────────────────
        elif pattern == "adaptive":
            complexity = invoke(
                "Classify the complexity of this question. Reply with exactly one word: "
                "'simple', 'medium', or 'complex'.\n\nQuestion: {q}",
                q=question
            ).strip().lower()
            output += f"**🎯 Complexity Classification:** `{complexity}`\n\n---\n\n"

            if "simple" in complexity:
                output += "**Answer (Direct LLM — no retrieval needed):**\n\n"
                output += invoke("Answer this concisely: {q}", q=question)
            elif has_store:
                store = _arag_store["store"]
                docs  = store.similarity_search(question, k=k)
                ctx   = "\n\n".join(d.page_content for d in docs)
                label = ("**Answer (Standard RAG):**\n\n" if "medium" in complexity
                         else "**Answer (Iterative RAG):**\n\n")
                output += label
                output += invoke(RAG_PROMPT, ctx=ctx, q=question)
            else:
                output += "**Answer (Direct LLM — no document indexed):**\n\n"
                output += invoke("Answer this as thoroughly as possible: {q}", q=question)

        # ── Self-Route RAG ─────────────────────────────────────────────────────
        elif pattern == "self_route":
            decision = invoke(
                "Can you answer this question accurately from your training knowledge alone? "
                "Reply 'yes' or 'no' with a brief reason.\n\nQuestion: {q}",
                q=question
            )
            output += f"**🛤️ Self-Routing Decision:**\n\n{decision}\n\n---\n\n"

            if "yes" in decision.lower()[:20]:
                output += "**Answer (Direct — retrieval skipped):**\n\n"
                output += invoke("Answer accurately and concisely: {q}", q=question)
            elif has_store:
                store = _arag_store["store"]
                docs  = store.similarity_search(question, k=k)
                ctx   = "\n\n".join(d.page_content for d in docs)
                output += "**Answer (RAG — retrieval chosen):**\n\n"
                output += invoke(RAG_PROMPT, ctx=ctx, q=question)
            else:
                output += "**Answer (Direct — no document available):**\n\n"
                output += invoke("Answer using your best knowledge, note uncertainty: {q}", q=question)

        yield output or error_md("Unknown pattern.")

    except Exception as e:
        yield error_md(str(e))


def build_tab(model_components: dict):
    gr.Markdown("# 🧠 Agentic RAG Systems\n"
                "_Router, Query Planning, Adaptive, CRAG, Self-Reflective, Speculative, Self-Route._")
    theory_card(THEORY)
    code_card(CODE_EXAMPLE)

    gr.Markdown("---\n## 🎮 Agentic RAG Demo")

    with gr.Tabs():
        with gr.Tab("Step 1 · Index Document (Optional)"):
            with gr.Row():
                with gr.Column():
                    file_upload = gr.File(
                        label="Upload PDF / DOCX / TXT",
                        file_types=[".pdf", ".txt", ".docx", ".md"],
                    )
                    text_input = gr.Textbox(
                        label="…or paste text directly",
                        lines=8,
                        placeholder="Optional — paste document text here…",
                    )
                    with gr.Row():
                        cs_sl = gr.Slider(100, 1500, step=50, value=400, label="Chunk Size")
                        ov_sl = gr.Slider(0, 300,  step=25, value=50,  label="Overlap")
                    index_btn = gr.Button("📥 Index Document", variant="primary")
                with gr.Column():
                    index_status = gr.Markdown(
                        "*Optional: index a document to enable RAG-based patterns.*\n\n"
                        "**CRAG** requires a document. "
                        "Router / Query Planning / Self-Reflective / Speculative "
                        "work without one but improve with a document."
                    )

        with gr.Tab("Step 2 · Run Agentic RAG"):
            with gr.Row():
                with gr.Column(scale=1):
                    question = gr.Textbox(label="Question", lines=3)
                    pattern_dd = gr.Dropdown(
                        label="Agentic RAG Pattern",
                        choices=[
                            ("🔀 RAG Router",           "router"),
                            ("📋 Query Planning RAG",   "query_planning"),
                            ("🎯 Adaptive RAG",         "adaptive"),
                            ("🔧 Corrective RAG (CRAG)", "crag"),
                            ("🔍 Self-Reflective RAG",  "self_reflective"),
                            ("⚡ Speculative RAG",       "speculative"),
                            ("🛤️ Self-Route RAG",       "self_route"),
                        ],
                        value="router",
                    )
                    k_sl = gr.Slider(1, 8, step=1, value=3, label="Top-K Chunks")
                    run_btn = gr.Button("▶ Run Agentic RAG", variant="primary",
                                       interactive=True)
                with gr.Column(scale=2):
                    output_md = gr.Markdown()

    index_btn.click(
        fn=index_document_arag,
        inputs=[
            file_upload, text_input, cs_sl, ov_sl,
            model_components["provider"], model_components["model"],
            model_components["api_key"], model_components["base_url"],
            model_components["temperature"],
        ],
        outputs=[index_status],
    )

    run_btn.click(
        fn=run_agentic_rag,
        inputs=[
            question, pattern_dd, k_sl,
            model_components["provider"], model_components["model"],
            model_components["api_key"], model_components["base_url"],
            model_components["temperature"],
        ],
        outputs=[output_md],
    )
