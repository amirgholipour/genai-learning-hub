"""
Module 8 — Memory Systems (Buffer, Vector Store, Entity, Summary)
"""
import gradio as gr
from utils.llm_factory import get_llm, get_embeddings, validate_config
from utils.ui_components import theory_card, code_card, error_md

THEORY = """
## 🧠 Memory Systems for LLM Applications

### Why Memory Matters
- By default, LLMs are **stateless** — each call is independent.
- Memory allows the system to **remember past interactions, facts, and context**.
- Critical for: chatbots, personal assistants, long-running agents, customer support.

---

### 🏗️ Memory Architecture Taxonomy

#### 1. Conversation Buffer Memory (Short-Term)
```
Turn 1: "My name is Alex."
Turn 2: "What is the capital of France?"    → "Paris"
Turn 3: "What is my name?"                 → "Alex" (from buffer)
         ↑ entire history kept in context
```
- Keeps ALL messages in the LLM's context window.
- **Limit**: context window fills up → use with sliding window trimming.

#### 2. Conversation Buffer Window Memory
```
Window size = 5 turns → only last 5 turns kept in memory
```
- Fixed-size rolling window; drops oldest turns.

#### 3. Vector Store Long-Term Memory
```
Turn 1: "I am allergic to peanuts."         → Embed + store in ChromaDB
Turn 50: "What foods should I avoid?"       → Recall "peanut allergy" from store
```
- Compress conversations into embeddings; retrieve relevant memories by query.
- **Unlimited** capacity; semantic recall.

#### 4. Entity Memory
```
User mentions "Apple" (company) → extract entity → store structured fact
   {"Apple": {"type": "company", "CEO": "Tim Cook", "founded": 1976}}
Retrieve entity when relevant to query.
```
- Maintains a dynamic knowledge graph of named entities.
- Best for: CRM, personal assistants, project management bots.

#### 5. Summary Memory
```
After every N turns: summarise conversation so far → store summary
Context = summary + last N raw turns
```
- Compresses long history into a rolling summary.
- Balances completeness with token efficiency.

---

### Memory Type Decision Guide
| Scenario | Recommended Memory |
|----------|-------------------|
| Short conversation (< 10 turns) | Buffer |
| Long conversation (> 20 turns) | Summary or Vector |
| Needs to recall specific facts from days ago | Vector Store |
| Tracks people, projects, companies | Entity |
| Balanced: context + efficiency | Summary |
| Multi-session persistence | Vector Store + DB |

---

### ✅ Pros & Cons
| Memory Type | Pros | Cons |
|-------------|------|------|
| Buffer | Simple; full context | Token limit; expensive for long convos |
| Window | Token-efficient | Loses old context completely |
| Vector | Unlimited history; semantic | Recall misses; requires embedding |
| Entity | Structured; accurate facts | Entity extraction can be wrong |
| Summary | Token-efficient | Lossy; slow to update |

---

### 🚀 Scalability Considerations
- **Persistence**: store memory in Redis (vector), PostgreSQL (entity), or MongoDB (summary).
- **Multi-session**: namespace memories by user ID for isolation.
- **Memory pruning**: auto-delete stale memories (>30 days without recall).
- **Hybrid memory**: combine short-term buffer + long-term vector for best of both.
- **Async recall**: retrieve long-term memories asynchronously while generating response.
"""

CODE_EXAMPLE = '''
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.memory import (
    ConversationBufferMemory,
    ConversationSummaryMemory,
    ConversationEntityMemory,
    VectorStoreRetrieverMemory,
)
from langchain.chains import ConversationChain
from langchain_core.prompts import PromptTemplate

llm = ChatOpenAI(model="gpt-4o-mini")

# ── 1. Buffer Memory ──────────────────────────────────────────────────────────
buffer_memory = ConversationBufferMemory()
chain_buffer  = ConversationChain(llm=llm, memory=buffer_memory, verbose=True)
chain_buffer.predict(input="Hi, I'm Alex!")
chain_buffer.predict(input="What's my name?")          # → "Alex"

# ── 2. Summary Memory ─────────────────────────────────────────────────────────
summary_memory = ConversationSummaryMemory(llm=llm)
chain_summary  = ConversationChain(llm=llm, memory=summary_memory)
for msg in long_conversation:
    chain_summary.predict(input=msg)
print(summary_memory.buffer)                           # rolling summary

# ── 3. Entity Memory ──────────────────────────────────────────────────────────
entity_memory = ConversationEntityMemory(llm=llm)
chain_entity  = ConversationChain(llm=llm, memory=entity_memory)
chain_entity.predict(input="Tell me about Apple Inc.")
chain_entity.predict(input="Who founded it?")
print(entity_memory.entity_store.store)                # {"Apple": {...}}

# ── 4. Vector Store Memory ────────────────────────────────────────────────────
embs     = OpenAIEmbeddings()
vs       = Chroma(collection_name="chat_memory", embedding_function=embs)
retriever = vs.as_retriever(search_kwargs={"k": 3})
vs_memory = VectorStoreRetrieverMemory(retriever=retriever)

vs_memory.save_context(
    {"input":  "I am a vegetarian."},
    {"output": "I'll remember that."},
)
vs_memory.load_memory_variables({"prompt": "What food should I avoid?"})
# → returns facts about vegetarianism from vector store
'''

# ── Per-session in-memory chat histories ─────────────────────────────────────
_chat_stores: dict[str, list] = {}


def chat_with_memory(user_msg, session_id, memory_type,
                     provider, model, api_key, base_url, temperature,
                     history):
    config = {"provider": provider, "model": model, "api_key": api_key,
              "base_url": base_url, "temperature": temperature}
    ok, err = validate_config(config)
    if not ok:
        history = history or []
        history.append((user_msg, error_md(err)))
        return history, history

    if not user_msg.strip():
        return history, history

    try:
        from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
        from langchain_core.output_parsers import StrOutputParser

        llm    = get_llm(config)
        parser = StrOutputParser()

        # Manage message history per session
        if session_id not in _chat_stores:
            _chat_stores[session_id] = []
        msg_history = _chat_stores[session_id]

        # Build context based on memory type
        if memory_type == "buffer":
            context_messages = msg_history[-20:]  # all messages
            sys_ctx = "You are a helpful assistant with full conversation memory."

        elif memory_type == "window":
            context_messages = msg_history[-6:]   # last 3 turns only
            sys_ctx = "You are a helpful assistant remembering the last 3 exchanges."

        elif memory_type == "summary":
            # Simple rolling summary
            if len(msg_history) > 6:
                recent = msg_history[-4:]
                to_summarise = msg_history[:-4]
                summary_text = "\n".join(
                    f"{'User' if isinstance(m, HumanMessage) else 'AI'}: {m.content[:100]}"
                    for m in to_summarise
                )
                summary_prompt_msgs = [
                    SystemMessage(content="Summarise this conversation in 2–3 sentences:"),
                    HumanMessage(content=summary_text),
                ]
                summary = parser.invoke(llm.invoke(summary_prompt_msgs))
                context_messages = [SystemMessage(content=f"Previous summary: {summary}")] + recent
            else:
                context_messages = msg_history
            sys_ctx = "You are a helpful assistant. Use the conversation summary for context."

        elif memory_type == "no_memory":
            context_messages = []
            sys_ctx = "You are a helpful assistant with NO conversation memory."

        else:
            context_messages = msg_history[-10:]
            sys_ctx = "You are a helpful assistant."

        messages = [SystemMessage(content=sys_ctx)] + list(context_messages) + [HumanMessage(content=user_msg)]
        response = parser.invoke(llm.invoke(messages))

        msg_history.append(HumanMessage(content=user_msg))
        msg_history.append(AIMessage(content=response))

        history = history or []
        history.append((user_msg, response))
        return history, history

    except Exception as e:
        history = history or []
        history.append((user_msg, error_md(str(e))))
        return history, history


def clear_session(session_id):
    _chat_stores.pop(session_id, None)
    return [], []


def build_tab(model_components: dict):
    gr.Markdown("# 🧠 Memory Systems\n"
                "_Buffer, Window, Summary — compare how different memory types affect conversation._")
    theory_card(THEORY)
    code_card(CODE_EXAMPLE)

    gr.Markdown("---\n## 🎮 Memory Chat Demo")

    session_state = gr.State([])
    session_id    = gr.State("session_1")

    with gr.Row():
        with gr.Column(scale=1):
            memory_type_dd = gr.Dropdown(
                label="Memory Type",
                choices=[
                    ("📋 Buffer (full history)", "buffer"),
                    ("🪟 Window (last 3 turns)", "window"),
                    ("📝 Summary (compressed)", "summary"),
                    ("❌ No Memory (stateless)", "no_memory"),
                ],
                value="buffer",
            )
            gr.Markdown(
                "**Test strategy:** Ask the bot your name early, then ask again much later "
                "to see if memory retention differs by type."
            )
            clear_btn = gr.Button("🗑️ Clear Conversation", variant="secondary")

        with gr.Column(scale=3):
            chatbot   = gr.Chatbot(label="Memory Chat", height=400)
            msg_input = gr.Textbox(label="Message", placeholder="Type a message…")
            send_btn  = gr.Button("Send", variant="primary")

    send_btn.click(
        fn=chat_with_memory,
        inputs=[
            msg_input, session_id, memory_type_dd,
            model_components["provider"], model_components["model"],
            model_components["api_key"], model_components["base_url"],
            model_components["temperature"],
            session_state,
        ],
        outputs=[chatbot, session_state],
    ).then(lambda: "", outputs=[msg_input])

    msg_input.submit(
        fn=chat_with_memory,
        inputs=[
            msg_input, session_id, memory_type_dd,
            model_components["provider"], model_components["model"],
            model_components["api_key"], model_components["base_url"],
            model_components["temperature"],
            session_state,
        ],
        outputs=[chatbot, session_state],
    ).then(lambda: "", outputs=[msg_input])

    clear_btn.click(fn=clear_session, inputs=[session_id], outputs=[chatbot, session_state])
