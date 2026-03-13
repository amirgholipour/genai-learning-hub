"""
Module 6 — Multi-Agent Systems (Supervisor, Hierarchical, Collaborative)
"""
import gradio as gr
from utils.llm_factory import get_llm, validate_config
from utils.ui_components import theory_card, code_card, error_md

THEORY = """
## 🏢 Multi-Agent Systems

### What Are They?
- **Multi-agent systems** distribute complex tasks across multiple specialised LLM agents.
- Each agent has a **specific role, tools, and knowledge scope**.
- Agents communicate via structured messages — their outputs feed into each other.
- Enables parallelism, specialisation, and checks-and-balances.

---

### 🏗️ Architecture Patterns

#### 1. Supervisor (Star Topology)
```
              ┌───────────────────┐
              │   SUPERVISOR      │ ← Routes tasks, aggregates results
              │   (orchestrator)  │
              └─────────┬─────────┘
              ┌─────────┼─────────┐
              ▼         ▼         ▼
        [Research]  [Writer]  [Critic]  ← Specialised worker agents
```
- Supervisor decides which agent to call next based on current state.
- Clean separation of concerns; easy to add new workers.

#### 2. Hierarchical Agents
```
CEO Agent
├── CTO Agent
│   ├── Backend Developer Agent
│   └── DevOps Agent
└── CMO Agent
    ├── Content Writer Agent
    └── SEO Analyst Agent
```
- Multiple layers of delegation.
- Top-level agents handle high-level strategy; bottom-level handle execution.
- Scalable for very complex enterprises workflows.

#### 3. Collaborative / Debate Agents
```
Agent A: "The answer is X because..."
Agent B: "I disagree — the answer is Y because..."
Agent A: "Reconsidering... I concede point Z but still maintain..."
        ↓
   Judge Agent: "Final consensus: ..."
```
- Multiple agents argue different perspectives.
- Judge agent synthesises the consensus.
- Excellent for: fact-checking, red-teaming, policy analysis.

---

### Agent Communication Patterns
| Pattern | Description | Use Case |
|---------|-------------|----------|
| **Sequential** | A → B → C | Pipeline workflows |
| **Parallel** | A, B, C simultaneously | Independent sub-tasks |
| **Conditional** | Router decides A or B | Classification-driven flows |
| **Looped** | A → B → A (until done) | Iterative refinement |

---

### ✅ Pros & Cons
| **Pros** | **Cons** |
|----------|----------|
| Specialisation → higher quality per task | Complexity — harder to debug |
| Parallelism → lower wall-clock time | More LLM calls → higher cost |
| Modular — add/remove agents easily | Agent communication overhead |
| Built-in error checking via critics | Coordination failures can cascade |

---

### 🚀 Scalability Considerations
- **LangGraph**: model multi-agent systems as directed graphs with typed state — production-ready.
- **Async orchestration**: run independent agents concurrently with `asyncio.gather`.
- **Agent sandboxing**: give each agent its own vector store, tool set, and memory.
- **Tracing**: instrument with Langfuse to see the full agent graph execution.
- **Cost guardrails**: set per-agent token budgets; terminate if budget exceeded.
- **Human-in-the-loop**: insert approval nodes between agents for high-stakes decisions.
"""

CODE_EXAMPLE = '''
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import TypedDict, Annotated
import operator

# ── LangGraph Supervisor Pattern ──────────────────────────────────────────────
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# ── Define shared state ───────────────────────────────────────────────────────
class AgentState(TypedDict):
    task: str
    research_result: str
    draft: str
    critique: str
    final_output: str
    messages: Annotated[list, operator.add]

# ── Specialised agent functions ───────────────────────────────────────────────
def researcher(state: AgentState) -> AgentState:
    prompt = ChatPromptTemplate.from_template("Research this topic thoroughly: {task}")
    result = (prompt | llm | StrOutputParser()).invoke({"task": state["task"]})
    return {"research_result": result}

def writer(state: AgentState) -> AgentState:
    prompt = ChatPromptTemplate.from_template(
        "Write a structured document based on:\\nResearch: {research}\\nTask: {task}"
    )
    draft = (prompt | llm | StrOutputParser()).invoke({
        "research": state["research_result"], "task": state["task"]
    })
    return {"draft": draft}

def critic(state: AgentState) -> AgentState:
    prompt = ChatPromptTemplate.from_template(
        "Critique this draft and suggest improvements:\\n{draft}"
    )
    critique = (prompt | llm | StrOutputParser()).invoke({"draft": state["draft"]})
    return {"critique": critique}

def synthesiser(state: AgentState) -> AgentState:
    prompt = ChatPromptTemplate.from_template(
        "Produce the final output incorporating the critique.\\nDraft: {draft}\\nCritique: {critique}"
    )
    final = (prompt | llm | StrOutputParser()).invoke({
        "draft": state["draft"], "critique": state["critique"]
    })
    return {"final_output": final}

# ── Build the graph ───────────────────────────────────────────────────────────
graph = StateGraph(AgentState)
graph.add_node("researcher",  researcher)
graph.add_node("writer",      writer)
graph.add_node("critic",      critic)
graph.add_node("synthesiser", synthesiser)

graph.set_entry_point("researcher")
graph.add_edge("researcher",  "writer")
graph.add_edge("writer",      "critic")
graph.add_edge("critic",      "synthesiser")
graph.add_edge("synthesiser", END)

app = graph.compile()
result = app.invoke({"task": "Explain the impact of AI on the job market"})
print(result["final_output"])
'''


def run_multi_agent(task, mode, provider, model, api_key, base_url, temperature):
    config = {"provider": provider, "model": model, "api_key": api_key,
              "base_url": base_url, "temperature": temperature}
    ok, err = validate_config(config)
    if not ok:
        yield error_md(err)
        return
    if not task.strip():
        yield error_md("Enter a task.")
        return

    yield "*⏳ Running agents…*"

    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        llm = get_llm({**config, "temperature": 0.3})
        call = lambda tmpl, **kw: (ChatPromptTemplate.from_template(tmpl) | llm | StrOutputParser()).invoke(kw)

        if mode == "supervisor":
            yield "*⏳ Research Agent working…*"
            research = call("You are a Research Agent. Research this topic thoroughly:\n{t}", t=task)
            yield f"### 🔬 Research Agent\n\n{research}\n\n---\n*⏳ Writer Agent working…*"
            draft = call("You are a Writer Agent. Write a structured piece based on:\nResearch: {r}\nTopic: {t}", r=research, t=task)
            yield f"### 🔬 Research Agent\n\n{research}\n\n---\n### ✍️ Writer Agent\n\n{draft}\n\n---\n*⏳ Critic Agent reviewing…*"
            critique = call("You are a Critic Agent. Critique and improve:\n{d}", d=draft)
            yield f"### 🔬 Research Agent\n\n{research}\n\n---\n### ✍️ Writer Agent\n\n{draft}\n\n---\n### 🔍 Critic Agent\n\n{critique}\n\n---\n*⏳ Synthesising…*"
            final = call("You are a Synthesis Agent. Produce the final version incorporating critique.\nDraft: {d}\nCritique: {c}", d=draft, c=critique)
            yield (
                f"### 🔬 Research Agent\n\n{research}\n\n---\n"
                f"### ✍️ Writer Agent\n\n{draft}\n\n---\n"
                f"### 🔍 Critic Agent\n\n{critique}\n\n---\n"
                f"### ✅ Final Synthesis\n\n{final}"
            )

        elif mode == "debate":
            yield "*⏳ Agent A arguing…*"
            side_a = call("You are Agent A. Argue IN FAVOUR of this position with 3 strong points:\n{t}", t=task)
            yield f"### 🔵 Agent A (For)\n\n{side_a}\n\n---\n*⏳ Agent B countering…*"
            side_b = call("You are Agent B. Argue AGAINST with 3 strong counter-arguments:\n{t}\nAgent A said: {a}", t=task, a=side_a)
            yield f"### 🔵 Agent A (For)\n\n{side_a}\n\n---\n### 🔴 Agent B (Against)\n\n{side_b}\n\n---\n*⏳ Agent A rebutting…*"
            rebut  = call("Agent A's rebuttal to Agent B's arguments:\n{b}", b=side_b)
            yield f"### 🔵 Agent A (For)\n\n{side_a}\n\n---\n### 🔴 Agent B (Against)\n\n{side_b}\n\n---\n### 🔄 Agent A Rebuttal\n\n{rebut}\n\n---\n*⏳ Judge deliberating…*"
            judge  = call("You are a neutral Judge. Given both sides, provide a balanced consensus:\nFor: {a}\nAgainst: {b}\nRebuttal: {r}", a=side_a, b=side_b, r=rebut)
            yield (
                f"### 🔵 Agent A (For)\n\n{side_a}\n\n---\n"
                f"### 🔴 Agent B (Against)\n\n{side_b}\n\n---\n"
                f"### 🔄 Agent A Rebuttal\n\n{rebut}\n\n---\n"
                f"### ⚖️ Judge's Consensus\n\n{judge}"
            )

        elif mode == "parallel":
            yield "*⏳ Technical Agent analysing…*"
            tech    = call("Analyse the TECHNICAL aspects of:\n{t}", t=task)
            yield f"### 💻 Technical Agent\n\n{tech}\n\n---\n*⏳ Business Agent analysing…*"
            biz     = call("Analyse the BUSINESS aspects of:\n{t}", t=task)
            yield f"### 💻 Technical Agent\n\n{tech}\n\n---\n### 💼 Business Agent\n\n{biz}\n\n---\n*⏳ Ethics Agent analysing…*"
            ethical = call("Analyse the ETHICAL aspects of:\n{t}", t=task)
            yield f"### 💻 Technical Agent\n\n{tech}\n\n---\n### 💼 Business Agent\n\n{biz}\n\n---\n### ⚖️ Ethics Agent\n\n{ethical}\n\n---\n*⏳ Synthesising…*"
            synth   = call("Synthesise these three analyses into a balanced report.\nTechnical: {te}\nBusiness: {bi}\nEthical: {et}", te=tech, bi=biz, et=ethical)
            yield (
                f"### 💻 Technical Agent\n\n{tech}\n\n---\n"
                f"### 💼 Business Agent\n\n{biz}\n\n---\n"
                f"### ⚖️ Ethics Agent\n\n{ethical}\n\n---\n"
                f"### 📋 Synthesis\n\n{synth}"
            )

    except Exception as e:
        yield error_md(str(e))


def build_tab(model_components: dict):
    gr.Markdown("# 🏢 Multi-Agent Systems\n"
                "_Specialised agents collaborating: supervisor, debate, and parallel analysis._")
    theory_card(THEORY)
    code_card(CODE_EXAMPLE)

    gr.Markdown("---\n## 🎮 Multi-Agent Demo")

    with gr.Row():
        with gr.Column(scale=1):
            task_in = gr.Textbox(
                label="Topic / Task",
                placeholder="e.g. 'Evaluate the impact of remote work on company culture'",
                lines=4,
            )
            mode_dd = gr.Dropdown(
                label="Agent Architecture",
                choices=[
                    ("🏢 Supervisor (Research → Write → Critique → Synthesise)", "supervisor"),
                    ("⚖️ Debate (A vs B + Judge)", "debate"),
                    ("🔀 Parallel Analysis (Tech + Business + Ethics)", "parallel"),
                ],
                value="supervisor",
            )
            run_btn = gr.Button("▶ Run Multi-Agent", variant="primary")

        with gr.Column(scale=3):
            output_md = gr.Markdown()

    run_btn.click(
        fn=run_multi_agent,
        inputs=[
            task_in, mode_dd,
            model_components["provider"], model_components["model"],
            model_components["api_key"], model_components["base_url"],
            model_components["temperature"],
        ],
        outputs=[output_md],
    )
