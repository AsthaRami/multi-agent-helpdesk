# Multi-Agent Policy Operations Assistant

A standalone, portfolio-grade **Multi-Agent Policy Operations Assistant** built with **LangGraph**, **Groq API (`openai/gpt-oss-120b`)**, and **Streamlit**.

It routes user requests across specialized agent nodes to answer policy questions, draft structured support tickets, and calculate working-day SLA deadlines — with a full expandable **Agent Execution Trace** in the UI. It works standalone with clean mock policy data today and exposes a drop-in interface for `hybrid-policy-rag`.

---

## Architecture Flow

```mermaid
flowchart LR
    U["User Message"] --> R["router_node<br/>(intent classification)"]
    R -->|"policy_query"| P["policy_agent_node"]
    R -->|"ticket_draft / timeline_calc / general"| A["action_agent_node"]
    P --> T1["lookup_policy()<br/>RAG-compatible schema"]
    A --> T2["draft_support_ticket()"]
    A --> T3["calculate_working_days()"]
    T1 --> E["Answer + Citations + Agent Trace"]
    T2 --> E
    T3 --> E
```

### Graph Nodes (`graph.py`)
1. **`router_node`** — Classifies each request into `policy_query`, `ticket_draft`, `timeline_calc`, or `general` using Groq `openai/gpt-oss-120b`.
2. **`policy_agent_node`** — Calls `lookup_policy()` and synthesizes a concise, grounded response with citations.
3. **`action_agent_node`** — Extracts structured arguments and executes `draft_support_ticket()` or `calculate_working_days()`, or responds directly for general queries.

Every node appends a structured record to `agent_trace` in the graph state so the Streamlit UI can render **Router decision → Agent → Tool input/output & latency**.

> **Offline / Demo Fallback:** When `GROQ_API_KEY` is not set in `.env`, the app automatically switches to a clearly labeled **local fallback mode** (heuristic routing & extraction) so you can inspect the UI and trace without crashing. Once `GROQ_API_KEY` is configured, all routing, extraction, and synthesis run live on Groq `openai/gpt-oss-120b`.

---

## Project Structure

```text
.
├── app.py                  # Light SaaS Streamlit UI with execution trace
├── graph.py                # 3-node LangGraph StateGraph + Groq client
├── tools/
│   ├── __init__.py
│   ├── policy_tool.py      # lookup_policy() matching hybrid-policy-rag schema
│   └── action_tool.py      # draft_support_ticket() & calculate_working_days()
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Setup Instructions

### 1. Create a virtual environment and install dependencies

```bash
python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure your Groq API key

Copy `.env.example` to `.env` and add your key:

```bash
# Windows (PowerShell)
Copy-Item .env.example .env
# macOS / Linux
cp .env.example .env
```

```env
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Run the Streamlit app

```bash
streamlit run app.py
```

---

## Plugging in `hybrid-policy-rag`

`tools/policy_tool.py` returns the exact schema expected by your existing RAG engine:

```python
{
    "query": str,
    "answer": str,
    "grounded": bool,
    "citations": list,
    "latency_sec": float,
}
```

To connect your live retrieval pipeline:

1. Ensure `hybrid-policy-rag` is on your `PYTHONPATH` (or copy `rag_engine.py` and its index files into this project).
2. In `tools/policy_tool.py`, uncomment:
   ```python
   from rag_engine import query_policy_rag
   return query_policy_rag(query, top_k=4, use_rerank=False)
   ```
3. Remove or bypass the mock lookup block below it. No changes are needed in `graph.py` or `app.py`.

---

## Sample Prompts

- *"What is the refund timeline and what documents do I need to submit?"*
- *"How many books can I borrow from the library and what is the overdue fine?"*
- *"Are there any recent college notices about exams or minimum attendance?"*
- *"Calculate 10 working days from 2026-12-29 for a refund SLA deadline."*
- *"Draft an urgent support ticket for a fee refund stuck past 10 working days after receipt upload."*
