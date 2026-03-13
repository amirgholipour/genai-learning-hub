"""
Module 10 — Evaluation with RAGAS
"""
import gradio as gr
from utils.llm_factory import get_llm, get_embeddings, validate_config
from utils.ui_components import theory_card, code_card, error_md

THEORY = """
## 📐 Evaluation with RAGAS

### Why RAG Evaluation Is Hard
- You can't just check "is the answer correct?" — you need to know *why* it's wrong.
- Was the problem in the retrieval stage? The generation stage? The chunking?
- **RAGAS** (RAG Assessment) provides component-level metrics that pinpoint the failure.

---

### 🏗️ RAGAS Metric Framework

```
                    ┌──────────────────────────────────────────┐
                    │          RAGAS Evaluation Suite           │
                    └──────────────────────┬───────────────────┘
                                           │
          ┌─────────────────┬──────────────┼──────────────┬──────────────────┐
          ▼                 ▼              ▼              ▼                  ▼
   Faithfulness    Answer Relevancy  Context Precision  Context Recall  Answer Correctness
   (hallucination  (answer matches   (precision of      (recall of     (end-to-end quality)
    detection)      the question)    retrieved docs)    relevant docs)
```

---

### Metric Definitions

#### 1. Faithfulness (0–1)
- **Question**: Is every claim in the answer supported by the retrieved context?
- **How**: LLM extracts claims → checks each against context.
- **Score = supported_claims / total_claims**
- Low score → hallucination detected.

#### 2. Answer Relevancy (0–1)
- **Question**: How well does the answer address the original question?
- **How**: reverse-engineer N questions from the answer → compare to original question via embedding similarity.
- **Score = mean cosine similarity of reverse-engineered questions vs original**
- Low score → answer is off-topic or too generic.

#### 3. Context Precision (0–1)
- **Question**: What fraction of retrieved chunks are actually relevant?
- **How**: LLM grades each chunk as relevant or not.
- **Score = relevant_chunks / total_retrieved_chunks**
- Low score → retriever is noisy.

#### 4. Context Recall (0–1)
- **Question**: Were all the facts needed to answer the question retrieved?
- **How**: check which claims in the ground-truth answer are in the retrieved context.
- **Score = claims_in_context / total_claims_in_ground_truth**
- Low score → retriever missed important documents.

#### 5. Answer Correctness (0–1)
- **Question**: Is the answer factually correct compared to the ground truth?
- **How**: combine semantic similarity + factual overlap.
- Low score → end-to-end pipeline failure.

---

### How to Read Your RAGAS Report
| Metric Pattern | Diagnosis |
|----------------|-----------|
| Low Faithfulness | LLM is hallucinating; check prompt |
| Low Answer Relevancy | Answer drifts from question; check prompt |
| Low Context Precision | Retriever returning noise; tune k or add reranker |
| Low Context Recall | Retriever missing documents; tune chunking or embeddings |
| Low Answer Correctness | Full pipeline needs work |

---

### ✅ Pros & Cons
| **Pros** | **Cons** |
|----------|----------|
| Component-level diagnostics | Requires ground-truth annotations |
| Open-source (self-host) | RAGAS evaluation itself uses LLM → adds cost |
| Works without ground truth (some metrics) | Automated metrics ≠ human judgment |
| Integrates with Langfuse | Context recall requires labelled data |

---

### 🚀 Scalability Considerations
- **Automated pipeline**: run RAGAS on every CI/CD merge to catch quality regressions.
- **Dataset curation**: build a golden dataset of 50–100 representative Q&A pairs.
- **Cost control**: use a cheap LLM (GPT-3.5 / Haiku) for RAGAS evaluator.
- **Batch evaluation**: evaluate entire datasets offline, not per-request.
- **Threshold alerts**: fail the build if Faithfulness < 0.85 or Context Precision < 0.70.
"""

CODE_EXAMPLE = '''
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    answer_correctness,
)
from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# ── Prepare your evaluation dataset ──────────────────────────────────────────
# Each row: question | contexts | answer | ground_truth (optional)
data = {
    "question":     ["What is RAG?", "Who invented transformers?"],
    "contexts":     [
        ["RAG stands for Retrieval-Augmented Generation. It combines retrieval..."],
        ["The Transformer architecture was introduced by Vaswani et al. in 2017..."],
    ],
    "answer":       [
        "RAG is a technique that retrieves relevant documents before generating an answer.",
        "Transformers were invented by Vaswani et al. at Google in 2017.",
    ],
    "ground_truth": [
        "RAG combines retrieval and generation to ground LLM answers in external knowledge.",
        "Ashish Vaswani and colleagues introduced transformers in the paper 'Attention Is All You Need' (2017).",
    ],
}
dataset = Dataset.from_dict(data)

# ── Configure RAGAS to use your LLM ──────────────────────────────────────────
ragas_llm  = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini"))
ragas_embs = LangchainEmbeddingsWrapper(OpenAIEmbeddings())

# ── Run evaluation ────────────────────────────────────────────────────────────
result = evaluate(
    dataset=dataset,
    metrics=[faithfulness, answer_relevancy, context_precision,
             context_recall, answer_correctness],
    llm=ragas_llm,
    embeddings=ragas_embs,
)

print(result.to_pandas())
# | question | faithfulness | answer_relevancy | context_precision | ... |
# |----------|-------------|-----------------|------------------|----|
# | What is RAG? | 0.95 | 0.88 | 0.90 | ... |
'''


def run_evaluation(q_raw, ctx_raw, answer_raw, gt_raw,
                   provider, model, api_key, base_url, temperature):
    config = {"provider": provider, "model": model, "api_key": api_key,
              "base_url": base_url, "temperature": temperature}
    ok, err = validate_config(config)
    if not ok:
        yield error_md(err), None
        return

    questions = [l.strip() for l in q_raw.strip().split("\n") if l.strip()]
    answers   = [l.strip() for l in answer_raw.strip().split("\n") if l.strip()]
    contexts  = [[c.strip()] for c in ctx_raw.strip().split("\n") if c.strip()]

    if not questions or not answers:
        yield error_md("Provide at least one question and one answer."), None
        return

    # Pad to same length
    n = max(len(questions), len(answers), len(contexts))
    while len(questions) < n: questions.append(questions[-1])
    while len(answers)   < n: answers.append(answers[-1])
    while len(contexts)  < n: contexts.append(contexts[-1])

    yield "*⏳ Running RAGAS evaluation (this may take a minute)…*", None

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (faithfulness, answer_relevancy, context_precision,
                                   context_recall, answer_correctness)
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper

        data = {
            "question": questions[:n],
            "contexts":  contexts[:n],
            "answer":    answers[:n],
        }
        if gt_raw.strip():
            gts = [l.strip() for l in gt_raw.strip().split("\n") if l.strip()]
            while len(gts) < n: gts.append(gts[-1])
            data["ground_truth"] = gts[:n]

        dataset   = Dataset.from_dict(data)
        llm       = get_llm(config)
        embs      = get_embeddings(config)
        ragas_llm  = LangchainLLMWrapper(llm)
        ragas_embs = LangchainEmbeddingsWrapper(embs)

        metrics = [faithfulness, answer_relevancy, context_precision]
        if data.get("ground_truth"):
            metrics += [context_recall, answer_correctness]
        result  = evaluate(dataset=dataset, metrics=metrics,
                           llm=ragas_llm, embeddings=ragas_embs)

        df = result.to_pandas()

        # Summary markdown
        means = {col: round(df[col].mean(), 3)
                 for col in df.columns if col not in ("question", "answer", "contexts", "ground_truth")}
        md = "### 📊 RAGAS Evaluation Results\n\n"
        md += "| Metric | Score | Status |\n|--------|-------|--------|\n"
        for metric, score in means.items():
            status = "✅ Good" if score >= 0.7 else ("⚠️ Fair" if score >= 0.5 else "❌ Poor")
            bar    = "█" * int(score * 10) + "░" * (10 - int(score * 10))
            md += f"| **{metric}** | `{bar}` {score} | {status} |\n"

        md += f"\n*Evaluated {n} question(s) using `{model}`*"

        # Plotly radar
        try:
            import plotly.graph_objects as go
            cats   = list(means.keys())
            values = list(means.values()) + [list(means.values())[0]]
            cats   = cats + [cats[0]]
            fig = go.Figure(go.Scatterpolar(
                r=values, theta=cats, fill="toself",
                line_color="#6366F1", fillcolor="rgba(99,102,241,0.2)"
            ))
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                title="RAGAS Radar Chart",
                paper_bgcolor="#1e1e2e", font_color="white", height=350,
            )
            yield md, fig
        except Exception:
            yield md, None

    except Exception as e:
        yield error_md(str(e)), None


def build_tab(model_components: dict):
    gr.Markdown("# 📐 Evaluation — RAGAS\n"
                "_Measure RAG quality: faithfulness, relevancy, precision, recall._")
    theory_card(THEORY)
    code_card(CODE_EXAMPLE)

    gr.Markdown("---\n## 🎮 RAGAS Evaluation Demo\n"
                "_Enter one item per line. Questions, contexts, and answers must be aligned (same row)._")

    with gr.Row():
        with gr.Column(scale=1):
            q_tb  = gr.Textbox(label="Questions (one per line)",
                                placeholder="What is RAG?\nWho invented transformers?",
                                lines=4)
            ctx_tb = gr.Textbox(label="Retrieved Contexts (one per line — one context per question)",
                                 placeholder="RAG combines retrieval and generation…\nTransformers were introduced in 2017…",
                                 lines=4)
            ans_tb = gr.Textbox(label="Generated Answers (one per line)",
                                 placeholder="RAG is a technique that retrieves docs before generating…\nTransformers were invented by Vaswani et al. in 2017.",
                                 lines=4)
            gt_tb  = gr.Textbox(label="Ground Truth (optional, one per line)",
                                  placeholder="RAG grounds LLM answers in retrieved knowledge.\nVaswani et al. introduced Transformers in 'Attention Is All You Need' (2017).",
                                  lines=4)
            run_btn = gr.Button("▶ Run RAGAS Evaluation", variant="primary")

        with gr.Column(scale=2):
            result_md  = gr.Markdown()
            result_fig = gr.Plot()

    run_btn.click(
        fn=run_evaluation,
        inputs=[
            q_tb, ctx_tb, ans_tb, gt_tb,
            model_components["provider"], model_components["model"],
            model_components["api_key"], model_components["base_url"],
            model_components["temperature"],
        ],
        outputs=[result_md, result_fig],
    )

    gr.Markdown("""
---
### 📖 Interpretation Guide
| Score | Meaning |
|-------|---------|
| 0.9 – 1.0 | Excellent |
| 0.7 – 0.9 | Good — production ready |
| 0.5 – 0.7 | Fair — needs improvement |
| < 0.5 | Poor — fix retrieval or generation |
""")
