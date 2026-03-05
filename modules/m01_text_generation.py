"""
Module 1.1 — Text Generation
"""
import gradio as gr
from utils.llm_factory import get_llm, validate_config
from utils.ui_components import theory_card, code_card, error_md

# ─────────────────────────────────────────────────────────────────────────────
THEORY = """
## 📝 Text Generation with LLMs

### What Is It?
- **Text generation** is the core capability of Large Language Models (LLMs): given an input
  prompt, the model predicts the most likely next tokens iteratively until a stop condition.
- Every downstream application (RAG, agents, summarisation) is built on this foundation.
- The LLM does not "know" facts in a database sense — it has **parametric knowledge** baked
  into billions of weights during training.

---

### 🏗️ Architecture

```
User Prompt
    │
    ▼
┌─────────────────────┐
│   Tokeniser         │  Text → token IDs
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Transformer Stack  │  N × (Multi-Head Attention + FFN)
│  (decoder-only)     │
└─────────┬───────────┘
          │  logits over vocabulary
          ▼
┌─────────────────────┐
│  Sampling / Decoding│  temperature · top-p · top-k
└─────────┬───────────┘
          │  next token ID
          ▼
    Detokeniser → text
```

---

### ⚙️ Key Parameters
| Parameter | Effect | Typical Range |
|-----------|--------|---------------|
| **Temperature** | Higher → more creative / random | 0 (greedy) – 1.5 |
| **Top-p (nucleus)** | Restrict to top-p probability mass | 0.8 – 1.0 |
| **Max tokens** | Hard stop on output length | 64 – 4096 |
| **System prompt** | Persona / instruction injected before user turn | any string |
| **Stop sequences** | Tokens that halt generation | e.g. `\\n`, `###` |

---

### ✅ Pros & Cons
| **Pros** | **Cons** |
|----------|----------|
| Zero training overhead — use off-the-shelf | Hallucinations (confident wrong answers) |
| Supports any language & domain via prompting | Cost scales with tokens |
| Easy to iterate via prompt changes | No guaranteed format (unless forced) |
| Strong few-shot learning | Non-deterministic (varies run-to-run) |

---

### 🚀 Scalability Considerations
- **Streaming**: use `stream=True` to return tokens progressively — reduces perceived latency.
- **Batching**: process multiple prompts in one API call (provider-dependent).
- **Caching**: cache identical prompts with a hash-keyed store to avoid duplicate API calls.
- **Prompt compression**: strip redundant words from long prompts using LLMLingua.
- **Model tiers**: route simple queries to a small/fast model, complex to a large/slow model.
- **Rate limiting**: implement exponential back-off on 429 errors across all providers.

---

### 🔑 Best Practices
- Always include a **system prompt** to anchor model behaviour.
- Use **structured output** (JSON mode / Pydantic) for machine-readable responses.
- Log every LLM call (prompt + response + token count + latency) for debugging.
- Monitor **token costs** per user / feature to avoid budget surprises.
- Set **max_tokens** explicitly — open-ended generation is expensive.
"""

CODE_EXAMPLE = '''
from langchain_openai import ChatOpenAI          # swap provider freely
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

# 1. Instantiate model
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# 2. Build a simple chain
chain = llm | StrOutputParser()

# 3. Invoke
messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Explain quantum computing in 3 bullet points."),
]
response = chain.invoke(messages)
print(response)

# 4. Stream tokens (great for UI)
for chunk in chain.stream(messages):
    print(chunk, end="", flush=True)
'''

# ─────────────────────────────────────────────────────────────────────────────
# Demo logic
# ─────────────────────────────────────────────────────────────────────────────

def run_generation(system_prompt, user_prompt, max_tokens, temperature,
                   provider, model, api_key, base_url):
    config = {"provider": provider, "model": model, "api_key": api_key,
              "base_url": base_url, "temperature": temperature}
    ok, err = validate_config(config)
    if not ok:
        yield error_md(err)
        return
    if not user_prompt.strip():
        yield error_md("Please enter a prompt.")
        return

    try:
        from langchain_core.messages import SystemMessage, HumanMessage
        from langchain_core.output_parsers import StrOutputParser
        llm = get_llm(config)
        chain = llm | StrOutputParser()
        messages = []
        if system_prompt.strip():
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=user_prompt))

        result = ""
        for chunk in chain.stream(messages):
            result += chunk
            yield result
    except Exception as e:
        yield error_md(str(e))


# ─────────────────────────────────────────────────────────────────────────────
# UI builder
# ─────────────────────────────────────────────────────────────────────────────

def build_tab(model_components: dict):
    gr.Markdown("# 📝 Text Generation\n"
                "_The foundation of every LLM application — prompt in, text out._")

    theory_card(THEORY)
    code_card(CODE_EXAMPLE)

    gr.Markdown("---\n## 🎮 Interactive Demo")

    with gr.Row():
        with gr.Column(scale=1):
            system_prompt = gr.Textbox(
                label="System Prompt",
                value="You are a helpful, concise assistant.",
                lines=3,
            )
            user_prompt = gr.Textbox(
                label="User Prompt",
                placeholder="e.g. Explain transformers in 3 bullet points.",
                lines=5,
            )
            with gr.Row():
                max_tokens_sl = gr.Slider(64, 2048, step=64, value=512,
                                          label="Max Tokens")
            run_btn = gr.Button("▶ Generate", variant="primary")

        with gr.Column(scale=2):
            output_md = gr.Markdown(label="Response")

    run_btn.click(
        fn=run_generation,
        inputs=[
            system_prompt, user_prompt, max_tokens_sl,
            model_components["temperature"],
            model_components["provider"],
            model_components["model"],
            model_components["api_key"],
            model_components["base_url"],
        ],
        outputs=[output_md],
    )

    gr.Markdown("""
---
### 💡 Try These Prompts
- *"Write a haiku about neural networks."*
- *"List 5 Python tips for beginners as JSON."*
- *"Compare GPT-4 and Gemini in a table."*
- *"Continue this story: 'The robot opened its eyes for the first time…'"*
""")
