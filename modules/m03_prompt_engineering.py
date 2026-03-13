"""
Module 1.3 — Prompt Engineering
"""
import gradio as gr
from utils.llm_factory import get_llm, validate_config
from utils.ui_components import theory_card, code_card, error_md

THEORY = """
## 🎯 Prompt Engineering

### What Is It?
- **Prompt engineering** is the craft of designing inputs to LLMs to reliably elicit desired
  outputs — without changing model weights.
- Small wording changes can dramatically shift quality, format, and accuracy.
- A critical skill before reaching for fine-tuning (expensive) or RAG (complex).

---

### 🏗️ Core Techniques

#### 1. Zero-Shot
```
Prompt: "Classify the sentiment of this review: 'Great product!'"
→  LLM relies purely on pre-trained knowledge
```

#### 2. Few-Shot
```
Prompt:
  Review: "Terrible!"     → Negative
  Review: "Loved it!"     → Positive
  Review: "It's okay."    → ???
→  In-context learning from examples
```

#### 3. Chain-of-Thought (CoT)
```
Prompt: "Let's think step by step: If a train travels 60 mph for 2.5 hours…"
→  Forces model to reason before answering — dramatically improves accuracy on maths/logic
```

#### 4. ReAct (Reason + Act)
```
Thought: I need to find the capital of France.
Action: search("capital of France")
Observation: Paris
Answer: Paris
```

#### 5. Self-Consistency
- Sample N independent CoT completions → majority vote → more robust answer.

---

### Prompt Template Anatomy
```
[System Role]      ← Who the model is + constraints
[Context / Tools]  ← Background info, retrieved docs
[Few-Shot Examples]← Optional demonstrations
[User Turn]        ← The actual request
[Format Hint]      ← "Respond as JSON with keys: …"
```

---

### ✅ Pros & Cons
| **Pros** | **Cons** |
|----------|----------|
| No training cost | Brittle to rephrasing |
| Instant iteration | Max context window limits examples |
| Works across providers | Few-shot adds token cost |
| Format enforcement via hints | Model may ignore instructions |

---

### 🚀 Scalability Considerations
- **Prompt versioning**: store prompts in a registry (LangSmith Hub / plain DB) with version IDs.
- **A/B testing**: serve two prompt variants to equal traffic; measure quality metric.
- **Dynamic few-shot selection**: retrieve the most relevant examples from a vector store at runtime.
- **Template caching**: Anthropic / OpenAI support prompt caching to reduce latency on repeated prefixes.
- **Prompt compression**: use LLMLingua to strip filler tokens from long system prompts.
"""

CODE_EXAMPLE = '''
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(model="gpt-4o-mini")

# ── Zero-shot ────────────────────────────────────────────────────────────────
zero_shot_chain = (
    ChatPromptTemplate.from_messages([
        ("system", "You are a sentiment classifier. Reply with only: Positive, Negative, or Neutral."),
        ("human",  "{review}"),
    ])
    | llm
    | StrOutputParser()
)
print(zero_shot_chain.invoke({"review": "This product changed my life!"}))

# ── Few-shot ─────────────────────────────────────────────────────────────────
examples = [
    {"input": "Terrible quality.",    "output": "Negative"},
    {"input": "Absolutely love it!",  "output": "Positive"},
    {"input": "It is what it is.",    "output": "Neutral"},
]
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"), ("ai", "{output}")
])
few_shot_prompt = FewShotChatMessagePromptTemplate(
    examples=examples, example_prompt=example_prompt
)
full_prompt = ChatPromptTemplate.from_messages([
    ("system", "Classify sentiment."),
    few_shot_prompt,
    ("human", "{review}"),
])
chain = full_prompt | llm | StrOutputParser()
print(chain.invoke({"review": "Not bad, but could be better."}))

# ── Chain-of-Thought ─────────────────────────────────────────────────────────
cot_template = ChatPromptTemplate.from_template(
    "Think step by step before answering. {question}"
)
cot_chain = cot_template | llm | StrOutputParser()
print(cot_chain.invoke({"question": "Is 997 a prime number?"}))
'''


def run_prompt_comparison(technique, user_input, system_prompt,
                          provider, model, api_key, base_url, temperature):
    config = {"provider": provider, "model": model, "api_key": api_key,
              "base_url": base_url, "temperature": temperature}
    ok, err = validate_config(config)
    if not ok:
        yield error_md(err), error_md(err)
        return
    if not user_input.strip():
        yield error_md("Please enter a prompt."), ""
        return

    yield "*⏳ Running basic prompt…*", "*⏳ Waiting…*"

    try:
        from langchain_core.messages import SystemMessage, HumanMessage
        from langchain_core.output_parsers import StrOutputParser
        llm = get_llm(config)
        chain = llm | StrOutputParser()

        # Basic response
        basic_msgs = [HumanMessage(content=user_input)]
        if system_prompt.strip():
            basic_msgs.insert(0, SystemMessage(content=system_prompt))
        basic = chain.invoke(basic_msgs)

        yield basic, "*⏳ Running enhanced prompt…*"

        # Enhanced with CoT or structure
        enhanced_prompt = user_input
        if technique == "chain-of-thought":
            enhanced_prompt = "Let's think step by step.\n\n" + user_input
        elif technique == "few-shot":
            enhanced_prompt = (
                "Here are examples:\n"
                "Q: What is 2+2? A: 4\n"
                "Q: What is 10/2? A: 5\n"
                f"Now answer: {user_input}"
            )
        elif technique == "self-consistency":
            enhanced_prompt = (
                f"Answer independently three times then give a final consensus answer.\n{user_input}"
            )

        enhanced_msgs = [HumanMessage(content=enhanced_prompt)]
        if system_prompt.strip():
            enhanced_msgs.insert(0, SystemMessage(content=system_prompt))
        enhanced = chain.invoke(enhanced_msgs)

        yield basic, enhanced

    except Exception as e:
        yield error_md(str(e)), ""


def build_tab(model_components: dict):
    gr.Markdown("# 🎯 Prompt Engineering\n"
                "_Compare zero-shot, few-shot, CoT, and self-consistency side-by-side._")
    theory_card(THEORY)
    code_card(CODE_EXAMPLE)

    gr.Markdown("---\n## 🎮 A/B Prompt Comparison Demo")

    with gr.Row():
        with gr.Column():
            system_prompt = gr.Textbox(label="System Prompt",
                                       value="You are a helpful assistant.", lines=2)
            user_input = gr.Textbox(label="User Prompt",
                                    placeholder="Ask a question or give a task…",
                                    lines=4)
            technique_dd = gr.Dropdown(
                label="Enhancement Technique (right panel)",
                choices=["chain-of-thought", "few-shot", "self-consistency"],
                value="chain-of-thought",
            )
            run_btn = gr.Button("▶ Compare", variant="primary")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 🅐 Zero-Shot (Plain)")
            basic_out = gr.Markdown()
        with gr.Column():
            gr.Markdown("### 🅑 Enhanced Technique")
            enhanced_out = gr.Markdown()

    run_btn.click(
        fn=run_prompt_comparison,
        inputs=[
            technique_dd, user_input, system_prompt,
            model_components["provider"], model_components["model"],
            model_components["api_key"], model_components["base_url"],
            model_components["temperature"],
        ],
        outputs=[basic_out, enhanced_out],
    )
