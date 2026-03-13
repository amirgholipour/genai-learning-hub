"""
Module 8 — Memory Systems (Buffer, Vector Store, Entity, Summary)
"""
import gradio as gr
from utils.llm_factory import get_llm, get_embeddings, validate_config
from utils.document_utils import build_chroma_store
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
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser

llm   = ChatOpenAI(model="gpt-4o-mini")
chain = llm | StrOutputParser()

# ── 1. Buffer Memory (keep full history in a list) ───────────────────────────
history = []
def chat_buffer(user_input: str) -> str:
    history.append(HumanMessage(content=user_input))
    messages = [SystemMessage(content="You are a helpful assistant.")] + history
    response = chain.invoke(messages)
    history.append(AIMessage(content=response))
    return response

chat_buffer("Hi, I'm Alex!")
chat_buffer("What's my name?")       # → "Alex"

# ── 2. Window Memory (last N turns only) ─────────────────────────────────────
def chat_window(user_input: str, window: int = 6) -> str:
    history.append(HumanMessage(content=user_input))
    recent = history[-window:]        # keep only last N messages
    messages = [SystemMessage(content="You are a helpful assistant.")] + recent
    response = chain.invoke(messages)
    history.append(AIMessage(content=response))
    return response

# ── 3. Summary Memory (compress old turns into a summary) ───────────────────
def chat_summary(user_input: str) -> str:
    history.append(HumanMessage(content=user_input))
    if len(history) > 8:
        old = history[:-4]
        summary_text = "\\n".join(
            f"{'User' if isinstance(m, HumanMessage) else 'AI'}: {m.content[:100]}"
            for m in old
        )
        summary = chain.invoke([
            SystemMessage(content="Summarise this conversation in 2-3 sentences:"),
            HumanMessage(content=summary_text),
        ])
        context = [SystemMessage(content=f"Summary of earlier conversation: {summary}")] + history[-4:]
    else:
        context = history
    messages = [SystemMessage(content="You are a helpful assistant.")] + context
    response = chain.invoke(messages)
    history.append(AIMessage(content=response))
    return response

# ── 4. Vector Store Memory (semantic recall) ─────────────────────────────────
from langchain_community.vectorstores import Chroma

embs = OpenAIEmbeddings()
vs   = Chroma(collection_name="chat_memory", embedding_function=embs)

# Store a fact
vs.add_texts(["User said: I am a vegetarian."])

# Recall relevant memories before answering
query = "What food should I avoid?"
memories = vs.similarity_search(query, k=3)
context = "\\n".join(m.page_content for m in memories)
response = chain.invoke([
    SystemMessage(content=f"Relevant memories:\\n{context}"),
    HumanMessage(content=query),
])
'''

# ── Per-session in-memory chat histories ─────────────────────────────────────
_chat_stores:     dict[str, list]   = {}
_entity_knowledge: dict[str, dict]  = {}   # entity memory: session → {name: description}
_vec_mem_stores:   dict[str, object] = {}  # vector memory: session → FAISS store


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

        elif memory_type == "entity":
            entity_dict = _entity_knowledge.get(session_id, {})
            entity_ctx  = "\n".join(f"- {k}: {v}" for k, v in entity_dict.items()) or "None yet."
            sys_ctx = f"You are a helpful assistant. Known entities:\n{entity_ctx}"
            context_messages = msg_history[-4:]

        elif memory_type == "vector":
            from langchain_core.documents import Document
            store_key = f"vec_{session_id}"
            if store_key not in _vec_mem_stores and msg_history:
                embs = get_embeddings(config)
                docs = [
                    Document(page_content=f"User: {msg_history[i].content}\nAI: {msg_history[i+1].content}")
                    for i in range(0, len(msg_history) - 1, 2)
                ]
                if docs:
                    _vec_mem_stores[store_key] = build_chroma_store(
                        docs, embs, collection_name=store_key)
            if store_key in _vec_mem_stores:
                mem_docs = _vec_mem_stores[store_key].similarity_search(user_msg, k=3)
                mem_ctx  = "\n\n".join(d.page_content for d in mem_docs)
                sys_ctx  = f"You are a helpful assistant. Relevant past conversation:\n{mem_ctx}"
            else:
                sys_ctx = "You are a helpful assistant."
            context_messages = []

        elif memory_type == "no_memory":
            context_messages = []
            sys_ctx = "You are a helpful assistant with NO conversation memory."

        else:
            context_messages = msg_history[-10:]
            sys_ctx = "You are a helpful assistant."

        messages = [SystemMessage(content=sys_ctx)] + list(context_messages) + [HumanMessage(content=user_msg)]
        response = parser.invoke(llm.invoke(messages))

        # Entity memory: extract new entities from this exchange and update knowledge store
        if memory_type == "entity":
            try:
                import json
                extract_prompt = (
                    "Extract named entities (people, places, companies, products) from this text "
                    "as a JSON dict {\"name\": \"brief description\"}. Return {} if none found.\n\n"
                    f"Text: {user_msg} {response}"
                )
                raw = (ChatPromptTemplate.from_template("{t}") | llm | StrOutputParser()).invoke(
                    {"t": extract_prompt})
                new_entities = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
                _entity_knowledge.setdefault(session_id, {}).update(new_entities)
            except Exception:
                pass

        # Vector memory: invalidate store so it's rebuilt on next turn with new exchange included
        if memory_type == "vector":
            _vec_mem_stores.pop(f"vec_{session_id}", None)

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
    _entity_knowledge.pop(session_id, None)
    _vec_mem_stores.pop(f"vec_{session_id}", None)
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
                    ("👤 Entity (named entities)", "entity"),
                    ("🔢 Vector Store (semantic)", "vector"),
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
