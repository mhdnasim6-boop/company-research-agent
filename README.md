# Company Research Agent

Enter a company name. An AI agent chooses which tools it needs, researches the company and writes a
one-page brief with source links. It then waits for a person to approve the brief or ask for changes.

Built with LangGraph, LangChain, MCP, SQLite and Streamlit.

```mermaid
flowchart TD
    C([Company name]) --> A[1. Agent: LLM decides]
    A <--> T[2. Tools]
    A -->|enough information| W[3. Write brief]
    W --> H{{4. Human review: pauses here}}
    H -->|needs changes| A
    H -->|approve| D([Final brief])
    D -.->|if an address was given| E[5. Send email]
```

## Tools

| Tool | Gets | Source |
|---|---|---|
| `search` | Products, competitors, anything else | DuckDuckGo, through an [MCP server](https://github.com/nickclyde/duckduckgo-mcp-server) |
| `search_news` | Recent headlines with dates | DuckDuckGo News |
| `get_company_profile` | Background facts, and whether the company is listed | Wikipedia, Wikidata |
| `get_stock_price` | Share price and one-year change | Yahoo Finance |
| `get_financials` | Revenue, profit, market value | Yahoo Finance |
| `convert_currency` | Currency conversion | Frankfurter |

None of these need an API key.

## Run it

Needs Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Before the last step, open `.env` and choose a model:

- **OpenAI (default):** add your `OPENAI_API_KEY`.
- **Ollama (free, local):** run `ollama pull qwen3:4b-instruct` (2.5 GB), then set
  `LLM_MODEL=ollama:qwen3:4b-instruct`. A brief takes about 2 minutes, and a change 2 to 4, on an M1 Mac with 8 GB of memory.

Email is optional. It needs a Gmail address and an
[app password](https://support.google.com/accounts/answer/185833).

## Design choices

- **The LLM cannot send email.** Sending is a separate step that runs only after a person approves.
- **The tool loop has limits:** six rounds, and six calls in each round. Repeated calls in a round are dropped.
- **The agent gets a progress note** each round, listing the basic research still missing. Whether to use the
  stock tools is left to the LLM.
- **A failed tool does not stop the agent.** It is told about the failure and carries on.
- **Links are checked.** Any link in the brief that no tool returned is flagged for the reviewer.
- **Progress is saved in SQLite**, so a paused brief survives a restart.

## Tests

```bash
pytest
python evaluate.py
```

`pytest` checks every path through the graph without a key or internet. `evaluate.py` runs 20 real
companies, 10 listed and 10 private. A company counts as correct only if the agent used stock tools when it is
listed (and not when it is private), and also did the basic research: profile, news and web search.

| Version | Tool-selection accuracy |
|---|---|
| `qwen2.5:3b` (Ollama) | 1/20 (5%) |
| `qwen3:4b-instruct` (Ollama) | 18/20 (90%) |
| `qwen3:4b-instruct`, with each search tracked in the progress note | **20/20 (100%)** |

One run per version, December 2026, always on the same 20 companies. It measures tool choice, not the quality of the writing.

## Limits

- A brief is only as good as its sources, so check it before you use it.
- The Yahoo Finance and DuckDuckGo libraries are unofficial and can be delayed, blocked or changed.
- There is no login. The app only accepts connections from your own computer.
- This is not investment advice.
