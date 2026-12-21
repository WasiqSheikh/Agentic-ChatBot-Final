# Agentic Chatbot (Final)

LangGraph + Groq chatbot with tools, RAG (PDF), SQLite memory, and human-in-the-loop stock purchase approval.

## Setup

1. Install [uv](https://docs.astral.sh/uv/) if you do not have it.
2. From this folder, install dependencies:

```powershell
uv sync
```

3. Create a `.env` file (copy from `.env.example`) and fill in your keys:

```text
GROQ_API_KEY=
GOOGLE_API_KEY=
TAVILY_API_KEY=
OPENWEATHER_API_KEY=
ALPHAVANTAGE_API_KEY=
```

## Run

```powershell
uv run streamlit run app.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`).

## Features to try

- Normal chat (UUID threads, SQLite persistence)
- Attach a PDF in the chat input, then ask questions about it (RAG)
- Weather, web search, calculator, stock price tools
- Ask to buy shares (e.g. “Buy 3 shares of AAPL”) → Approve / Reject (HITL)

## Project layout

| File | Role |
|------|------|
| `app.py` | Streamlit UI |
| `backend.py` | LangGraph graph, tools, RAG, checkpoints |
| `.env` | API keys (not committed) |
| `pyproject.toml` / `uv.lock` | Dependencies (`uv sync`) |
