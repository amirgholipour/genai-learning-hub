"""
Module 5.1-5.2 — ReAct Agent & Tool Use
"""
import gradio as gr
from utils.llm_factory import get_llm, validate_config
from utils.ui_components import theory_card, code_card, error_md

THEORY = '''
## 🤖 ReAct Agent — Reason + Act

### What Is It?
- **ReAct** (Reason + Act) is a prompting paradigm where the agent alternates between:
  - **Thought**: internal reasoning about what to do next.
  - **Action**: calling a tool with specific inputs.
  - **Observation**: receiving the tool's output.
- This loop continues until the agent produces a **Final Answer**.
- Published by Yao et al. (2023) — dramatically outperforms pure chain-of-thought on tasks requiring grounding.

---

### 🏗️ ReAct Loop Architecture
```
User Task
    │
    ▼
┌───────────────────────────────────────┐
│  Thought: I need to find the current  │ ← LLM reasoning
│  population of France.                │
└────────────────────┬──────────────────┘
                     │
                     ▼
┌───────────────────────────────────────┐
│  Action: search("France population")  │ ← Tool call
└────────────────────┬──────────────────┘
                     │
                     ▼
┌───────────────────────────────────────┐
│  Observation: "France has ~68M people"│ ← Tool result
└────────────────────┬──────────────────┘
                     │  (loop repeats if more steps needed)
                     ▼
┌───────────────────────────────────────┐
│  Final Answer: France has ~68M people.│
└───────────────────────────────────────┘
```

---

### Built-In Tools (LangChain)
| Tool | What It Does | Use Case |
|------|-------------|---------|
| `DuckDuckGoSearchRun` | Web search (free, no key) | Current events, fact lookup |
| `WikipediaQueryRun` | Wikipedia articles | Background knowledge |
| `PythonREPLTool` | Execute Python code | Maths, data analysis |
| `Calculator` | Arithmetic | Avoid LLM maths errors |
| `Shell` | Run shell commands | System interaction |
| Custom `@tool` | Any Python function | Domain-specific actions |

---

### Custom Tool Definition
```python
from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """Get current weather for a city. Input: city name."""
    # call weather API
    return f"Sunny, 22°C in {city}"
```

---

### ✅ Pros & Cons
| **Pros** | **Cons** |
|----------|----------|
| Grounded in real-time external data | Multiple LLM calls → higher latency & cost |
| Transparent reasoning trace | Can get stuck in loops without stop condition |
| Easily extensible with new tools | Tool errors can cascade |
| Works with any LLM that supports tool-calling | Requires careful tool descriptions |

---

### 🚀 Scalability Considerations
- **Tool timeout**: wrap every tool with a timeout to prevent hanging.
- **Max iterations**: set `max_iterations=10` to prevent infinite loops.
- **Parallel tool calls**: modern LLMs (GPT-4o, Claude 3.5) support parallel tool invocations.
- **Tool result caching**: cache deterministic tool calls (Wikipedia lookup) by input hash.
- **Streaming**: use `astream_events` for real-time trace display in production UIs.
- **Observability**: trace every tool call with Langfuse for debugging and cost monitoring.
'''

CODE_EXAMPLE = '''
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.tools import tool
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate

# ── Define tools ──────────────────────────────────────────────────────────────
search    = DuckDuckGoSearchRun()
wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())

@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Input: Python math expression string."""
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"Error: {e}"

tools = [search, wikipedia, calculator]

# ── Create ReAct agent ────────────────────────────────────────────────────────
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

REACT_PROMPT = PromptTemplate.from_template("""
Answer the following question as best you can. You have access to these tools:

{tools}

Use the format:
Thought: <your reasoning>
Action: <tool name>
Action Input: <tool input>
Observation: <tool result>
... (repeat as needed)
Final Answer: <your answer>

Begin!
Question: {input}
{agent_scratchpad}
""")

agent = create_react_agent(llm=llm, tools=tools, prompt=REACT_PROMPT)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True, max_iterations=10)

result = executor.invoke({"input": "What is the GDP of France divided by its population?"})
print(result["output"])
'''


def run_react_agent(task,
                    provider, model, api_key, base_url, temperature):
    config = {"provider": provider, "model": model, "api_key": api_key,
              "base_url": base_url, "temperature": temperature}
    ok, err = validate_config(config)
    if not ok:
        return error_md(err)
    if not task.strip():
        return error_md("Enter a task for the agent.")

    try:
        from langchain_core.tools import tool
        from langchain.agents import AgentExecutor, create_react_agent
        from langchain_core.prompts import PromptTemplate

        @tool
        def calculator(expression: str) -> str:
            """Evaluate a safe mathematical expression (no imports allowed)."""
            try:
                allowed = {k: getattr(__import__("math"), k) for k in dir(__import__("math"))}
                return str(eval(expression, {"__builtins__": {}}, allowed))
            except Exception as e:
                return f"Calc error: {e}"

        @tool
        def word_counter(text: str) -> str:
            """Count words in the given text."""
            words = len(text.split())
            chars = len(text)
            return f"Words: {words}, Characters: {chars}"

        @tool
        def current_date(_: str = "") -> str:
            """Return the current date and time."""
            from datetime import datetime
            return datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")

        tools = [calculator, word_counter, current_date]

        # Try to add web search (optional)
        try:
            from langchain_community.tools import DuckDuckGoSearchRun
            tools.append(DuckDuckGoSearchRun())
        except Exception:
            pass

        llm = get_llm({**config, "temperature": 0})

        tool_descriptions = "\n".join(
            f"- {t.name}: {t.description}" for t in tools
        )

        REACT_PROMPT = PromptTemplate.from_template(
            "Answer the question using the available tools.\n\n"
            "Tools:\n{tools}\n\n"
            "Tool names: {tool_names}\n\n"
            "Format:\nThought: ...\nAction: <tool>\nAction Input: <input>\n"
            "Observation: ...\n(repeat)\nFinal Answer: ...\n\n"
            "Question: {input}\n{agent_scratchpad}"
        )

        agent    = create_react_agent(llm=llm, tools=tools, prompt=REACT_PROMPT)
        executor = AgentExecutor(
            agent=agent, tools=tools, verbose=False,
            max_iterations=8, return_intermediate_steps=True,
        )
        result = executor.invoke({"input": task})

        trace = ""
        for i, (action, obs) in enumerate(result.get("intermediate_steps", []), 1):
            trace += f"**Step {i}:**\n"
            trace += f"- 🔧 Tool: `{action.tool}`\n"
            trace += f"- 📥 Input: `{action.tool_input}`\n"
            trace += f"- 📤 Observation: {str(obs)[:300]}\n\n"

        return (
            f"### 🧠 Agent Reasoning Trace\n\n{trace}"
            f"---\n### ✅ Final Answer\n\n{result['output']}"
        )

    except Exception as e:
        return error_md(str(e))


def build_tab(model_components: dict):
    gr.Markdown("# 🤖 ReAct Agent\n"
                "_Reason, act, observe — agents that use tools to solve problems._")
    theory_card(THEORY)
    code_card(CODE_EXAMPLE)

    gr.Markdown("---\n## 🎮 Interactive ReAct Demo\n\n"
                "Available tools: **calculator**, **word_counter**, **current_date**, "
                "**web_search** (if DuckDuckGo is available).")

    with gr.Row():
        with gr.Column(scale=1):
            task_input = gr.Textbox(
                label="Agent Task",
                placeholder=(
                    "e.g. 'What is 1234 × 5678? Then count the words in the result.'\n"
                    "e.g. 'What is today's date? Calculate how many days until Dec 31.'"
                ),
                lines=4,
            )
            run_btn = gr.Button("▶ Run Agent", variant="primary")

        with gr.Column(scale=2):
            trace_md = gr.Markdown()

    run_btn.click(
        fn=run_react_agent,
        inputs=[
            task_input,
            model_components["provider"], model_components["model"],
            model_components["api_key"], model_components["base_url"],
            model_components["temperature"],
        ],
        outputs=[trace_md],
    )
