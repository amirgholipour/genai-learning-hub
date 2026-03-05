"""
Module 5.3-5.4 — Planning Agent (Plan-and-Execute) & Agent Memory
"""
import gradio as gr
from utils.llm_factory import get_llm, validate_config
from utils.ui_components import theory_card, code_card, error_md

THEORY = """
## 📋 Planning Agent (Plan-and-Execute)

### What Is It?
- **Planning agents** separate *thinking about what to do* from *doing it*.
- Two-phase approach:
  1. **Planner LLM**: decomposes the task into ordered sub-tasks.
  2. **Executor LLM/Agent**: executes each sub-task one-by-one, with results feeding into the next.
- Unlike ReAct (interleaved reasoning+acting), planning first creates a global plan.

---

### 🏗️ Architecture
```
User Goal
    │
    ▼
┌─────────────────────────┐
│  PLANNER (LLM)          │
│  Input:  user goal      │
│  Output: [step 1,       │
│           step 2,       │
│           step 3, ...]  │
└────────────┬────────────┘
             │  ordered plan
             ▼
┌─────────────────────────┐
│  EXECUTOR (Agent/Chain) │
│  Runs step 1 → result 1 │
│  Runs step 2 → result 2 │ ← can use prior results
│  Runs step 3 → result 3 │
└────────────┬────────────┘
             │
             ▼
         Final Answer
         (synthesised from all step results)
```

### Re-Planning
- After each step, the planner can *re-plan* based on the observed result.
- Enables handling unexpected failures (e.g. search returned no results → try a different query).

---

### When to Use Planning vs ReAct
| Scenario | Recommendation |
|----------|---------------|
| Complex multi-step task (5+ steps) | Planning Agent |
| Simple single-tool lookup | ReAct |
| Task with dependencies between steps | Planning Agent |
| Real-time, conversational interaction | ReAct |
| Research / data analysis workflows | Planning Agent |
| Customer support chatbot | ReAct |

---

### ✅ Pros & Cons
| **Pros** | **Cons** |
|----------|----------|
| Better for complex, multi-step tasks | More LLM calls (planner + executor) |
| Plan is inspectable and editable | Over-planning on simple tasks |
| Re-planning handles failures gracefully | Plan may be wrong from the start |
| Executor can be specialised per step type | Harder to implement than ReAct |

---

### 🚀 Scalability Considerations
- **Parallel execution**: independent steps can run concurrently with `asyncio.gather`.
- **Step caching**: cache results of expensive steps (web search, DB query) by input hash.
- **Human-in-the-loop**: pause after planning to let a human approve/edit the plan.
- **Max steps guardrail**: cap the plan at N steps to prevent runaway costs.
- **LangGraph integration**: model the plan as a DAG with conditional edges for re-planning.
"""

CODE_EXAMPLE = '''
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# ── 1. Planner: decompose goal into ordered steps ─────────────────────────────
PLANNER_PROMPT = ChatPromptTemplate.from_template("""
You are a task planner. Break the following goal into clear, ordered steps.
Each step should be a single, actionable task.
Output ONLY a numbered list.

Goal: {goal}
""")
planner_chain = PLANNER_PROMPT | llm | StrOutputParser()
plan = planner_chain.invoke({"goal": "Write a report on climate change impact on agriculture"})

# ── 2. Executor: run each step ────────────────────────────────────────────────
EXECUTOR_PROMPT = ChatPromptTemplate.from_template("""
Complete the following task.
Previous results (for context): {previous_results}

Current task: {step}

Provide a detailed, accurate response.
""")
executor_chain = EXECUTOR_PROMPT | llm | StrOutputParser()

steps = [line.strip() for line in plan.split("\\n") if line.strip()]
results = []
for step in steps:
    result = executor_chain.invoke({
        "step": step,
        "previous_results": "\\n".join(results[-2:]),  # last 2 results for context
    })
    results.append(result)

# ── 3. Synthesise final answer ────────────────────────────────────────────────
SYNTH_PROMPT = ChatPromptTemplate.from_template("""
Synthesise the following step results into a coherent final answer.
Step results: {results}
Original goal: {goal}
""")
final = (SYNTH_PROMPT | llm | StrOutputParser()).invoke({
    "results": "\\n\\n".join(results),
    "goal": "Write a report on climate change impact on agriculture"
})
print(final)
'''


def run_planning_agent(goal, provider, model, api_key, base_url, temperature):
    config = {"provider": provider, "model": model, "api_key": api_key,
              "base_url": base_url, "temperature": temperature}
    ok, err = validate_config(config)
    if not ok:
        return error_md(err), ""
    if not goal.strip():
        return error_md("Enter a goal for the agent."), ""

    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        llm = get_llm({**config, "temperature": 0})

        # Step 1: Plan
        planner_prompt = ChatPromptTemplate.from_template(
            "Break this goal into 3–6 clear, ordered steps. Output a numbered list only.\n\nGoal: {goal}"
        )
        plan_raw = (planner_prompt | llm | StrOutputParser()).invoke({"goal": goal})
        steps = [l.strip() for l in plan_raw.strip().split("\n") if l.strip() and l[0].isdigit()]

        plan_md = "### 📋 Execution Plan\n\n" + "\n".join(f"- {s}" for s in steps)

        # Step 2: Execute each step
        exec_prompt = ChatPromptTemplate.from_template(
            "Complete this specific task concisely (2–4 sentences).\n"
            "Context from previous steps: {prev}\n\nTask: {step}"
        )
        exec_chain = exec_prompt | llm | StrOutputParser()

        results = []
        trace   = "### 🔄 Execution Trace\n\n"
        for i, step in enumerate(steps, 1):
            prev   = "\n".join(results[-2:]) if results else "None yet."
            result = exec_chain.invoke({"prev": prev, "step": step})
            results.append(result)
            trace += f"**Step {i}:** {step}\n\n> {result}\n\n---\n\n"

        # Step 3: Synthesise
        synth_prompt = ChatPromptTemplate.from_template(
            "Synthesise these step results into a coherent final answer for the original goal.\n\n"
            "Goal: {goal}\n\nStep Results:\n{results}"
        )
        final = (synth_prompt | llm | StrOutputParser()).invoke({
            "goal": goal,
            "results": "\n\n".join(results)
        })

        trace += f"### ✅ Final Answer\n\n{final}"
        return plan_md, trace

    except Exception as e:
        return error_md(str(e)), ""


def build_tab(model_components: dict):
    gr.Markdown("# 📋 Planning Agent\n"
                "_Decompose complex goals into executable steps — then execute them._")
    theory_card(THEORY)
    code_card(CODE_EXAMPLE)

    gr.Markdown("---\n## 🎮 Plan-and-Execute Demo")

    with gr.Row():
        with gr.Column(scale=1):
            goal_input = gr.Textbox(
                label="Goal / Complex Task",
                placeholder=(
                    "e.g. 'Write a report on the pros and cons of solar energy.'\n"
                    "e.g. 'Create a study plan for learning Python in 30 days.'\n"
                    "e.g. 'Design an onboarding flow for a new SaaS product.'"
                ),
                lines=5,
            )
            run_btn = gr.Button("▶ Plan & Execute", variant="primary")

        with gr.Column(scale=1):
            plan_md = gr.Markdown(label="Plan")

        with gr.Column(scale=2):
            trace_md = gr.Markdown(label="Execution Trace")

    run_btn.click(
        fn=run_planning_agent,
        inputs=[
            goal_input,
            model_components["provider"], model_components["model"],
            model_components["api_key"], model_components["base_url"],
            model_components["temperature"],
        ],
        outputs=[plan_md, trace_md],
    )
