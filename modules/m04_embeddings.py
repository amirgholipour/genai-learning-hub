"""
Module 2 — Embeddings & Vector Search
"""
import gradio as gr
from utils.llm_factory import get_embeddings, validate_config
from utils.ui_components import theory_card, code_card, error_md

THEORY = """
## 🔢 Text Embeddings & Vector Search

### What Are Embeddings?
- **Embeddings** are dense, fixed-length numeric vectors that capture semantic meaning.
- Similar texts have vectors that are **close together** in high-dimensional space.
- This enables semantic search, clustering, deduplication, and retrieval.
- Typical dimensions: 384 (MiniLM), 1536 (text-embedding-3-small), 3072 (text-embedding-3-large).

---

### 🏗️ Embedding Pipeline
```
Text ──► Tokeniser ──► Encoder (BERT/Transformer) ──► [CLS] pooling ──► 1 × d vector
```

### Similarity Metrics
| Metric | Formula | Use When |
|--------|---------|----------|
| **Cosine** | cos(θ) = A·B / (‖A‖‖B‖) | Text similarity (default) |
| **Dot Product** | A·B | Embedding trained with dot-product |
| **Euclidean** | √Σ(Aᵢ−Bᵢ)² | When magnitude matters |

---

### 🗄️ Vector Databases Compared
| DB | Hosting | Indexing | Metadata Filter | Best For |
|----|---------|----------|-----------------|----------|
| **ChromaDB** | Local / Cloud | HNSW | ✅ Rich | Dev & prototyping |
| **FAISS** | Local (in-memory) | IVF / HNSW | ❌ Basic | Research, batch search |
| **Pinecone** | Fully managed | HNSW | ✅ Rich | Production SaaS |
| **Weaviate** | Self / Cloud | HNSW | ✅ Rich | Hybrid + GraphQL |
| **Qdrant** | Self / Cloud | HNSW | ✅ Rich | High-perf production |
| **pgvector** | Postgres extension | IVFFlat | ✅ SQL | Existing Postgres stack |

---

### ✅ Pros & Cons
| **Pros** | **Cons** |
|----------|----------|
| Language-agnostic semantic search | Fixed dimension — must pick model upfront |
| Sub-millisecond lookup at scale (HNSW) | Embedding cost for large corpora |
| Works for images, audio too | Approximate nearest-neighbour (not exact) |
| Multilingual with multilingual models | Embeddings can drift across model versions |

---

### 🚀 Scalability Considerations
- **HNSW index**: O(log n) query — scales to billions of vectors with Qdrant/Pinecone.
- **Batching**: embed 100–500 texts per API call, not one-at-a-time.
- **Caching**: store embeddings in a KV store keyed by content hash; re-embed only on change.
- **Sharding**: distribute index across nodes when > 10M vectors.
- **Quantisation**: INT8 quantised vectors use 4× less memory with ~1% recall loss.
- **Namespace isolation**: separate tenants / collections to avoid data leakage.
"""

CODE_EXAMPLE = '''
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

# 1. Create embeddings model
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# 2. Embed raw strings
texts = ["AI is transforming healthcare", "Machine learning powers search"]
vectors = embeddings.embed_documents(texts)
print(f"Vector dim: {len(vectors[0])}")           # 1536

# 3. Similarity search in-memory
query_vec = embeddings.embed_query("How is AI used in medicine?")

# 4. Build Chroma vector store
docs = [Document(page_content=t) for t in texts]
store = Chroma.from_documents(docs, embeddings, collection_name="demo")

# 5. Semantic search
results = store.similarity_search_with_score("AI in healthcare", k=2)
for doc, score in results:
    print(f"Score: {score:.3f} | {doc.page_content}")

# 6. FAISS (in-memory, no persistence)
from langchain_community.vectorstores import FAISS
faiss_store = FAISS.from_documents(docs, embeddings)
hits = faiss_store.similarity_search("machine learning", k=1)
'''


def run_similarity(sentences_raw, query,
                   provider, model, api_key, base_url, temperature):
    config = {"provider": provider, "model": model, "api_key": api_key,
              "base_url": base_url, "temperature": temperature}
    ok, err = validate_config(config)
    if not ok:
        yield error_md(err), None
        return

    sentences = [s.strip() for s in sentences_raw.strip().split("\n") if s.strip()]
    if len(sentences) < 2:
        yield error_md("Enter at least 2 sentences (one per line)."), None
        return
    if not query.strip():
        yield error_md("Enter a query sentence."), None
        return

    yield "*⏳ Computing embeddings…*", None

    try:
        import numpy as np
        embs_model = get_embeddings(config)

        all_texts = sentences + [query]
        vecs = embs_model.embed_documents(all_texts)
        vecs = np.array(vecs)

        # Cosine similarity
        def cosine(a, b):
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))

        query_vec = vecs[-1]
        scores = [(sentences[i], round(cosine(vecs[i], query_vec), 4))
                  for i in range(len(sentences))]
        scores.sort(key=lambda x: x[1], reverse=True)

        result_md = f"### 🔍 Similarity to: *\"{query}\"*\n\n"
        for sent, score in scores:
            bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
            result_md += f"**{score:.4f}** `{bar}` {sent}\n\n"

        # 2-D PCA plot
        try:
            import plotly.graph_objects as go
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2)
            coords = pca.fit_transform(vecs)
            labels = sentences + [f"🔍 QUERY: {query}"]
            colors = ["#6366F1"] * len(sentences) + ["#F59E0B"]
            fig = go.Figure(go.Scatter(
                x=coords[:, 0], y=coords[:, 1],
                mode="markers+text",
                text=labels,
                textposition="top center",
                marker=dict(size=12, color=colors),
            ))
            fig.update_layout(title="2-D PCA of Embeddings",
                              height=400,
                              paper_bgcolor="#1e1e2e",
                              plot_bgcolor="#1e1e2e",
                              font_color="white")
            yield result_md, fig
        except Exception:
            yield result_md, None

    except Exception as e:
        yield error_md(str(e)), None


def build_tab(model_components: dict):
    gr.Markdown("# 🔢 Embeddings & Vector Search\n"
                "_Semantics encoded as numbers — the backbone of RAG._")
    theory_card(THEORY)
    code_card(CODE_EXAMPLE)

    gr.Markdown("---\n## 🎮 Semantic Similarity Demo")

    with gr.Row():
        with gr.Column(scale=1):
            sentences_tb = gr.Textbox(
                label="Sentences (one per line)",
                value="Artificial intelligence is changing healthcare.\n"
                      "Machine learning powers modern search engines.\n"
                      "The stock market crashed yesterday.\n"
                      "Deep learning requires large datasets.\n"
                      "Python is a popular programming language.",
                lines=8,
            )
            query_tb = gr.Textbox(
                label="Query",
                value="How is AI used in medicine?",
            )
            run_btn = gr.Button("▶ Compute Similarity", variant="primary")

        with gr.Column(scale=2):
            result_md = gr.Markdown()
            plot_out = gr.Plot(label="PCA Embedding Visualisation")

    run_btn.click(
        fn=run_similarity,
        inputs=[
            sentences_tb, query_tb,
            model_components["provider"], model_components["model"],
            model_components["api_key"], model_components["base_url"],
            model_components["temperature"],
        ],
        outputs=[result_md, plot_out],
    )
