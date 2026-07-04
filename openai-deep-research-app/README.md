# OpenAI Deep Research CLI

A small, well-structured Python application that wraps **OpenAI's Deep
Research models** (`o3-deep-research` / `o4-mini-deep-research`) via the
**Responses API** behind a clean service layer and a command line
interface. This is a port of an earlier version built against Gemini's
Interactions API — see [Differences from the Gemini version](#differences-from-the-gemini-version)
for what changed and why.

## Project structure

```
openai-deep-research-app/
├── main.py                 # entry point
├── requirements.txt
├── .env.example             # copy to .env and fill in your API key
├── .gitignore
├── README.md
└── app/
    ├── __init__.py
    ├── config.py             # env-driven Settings, validated eagerly
    ├── exceptions.py         # DeepResearchAppError and subclasses
    ├── models.py             # ToolSpec, ResearchResult, Citation, ToolCallTrace
    ├── client.py             # thin wrapper around openai.OpenAI (Responses API)
    ├── research_service.py   # high level workflows (research/plan/stream)
    ├── cli.py                # argparse CLI, wires everything together
    └── utils.py              # logging + file saving helpers
```

Each layer has one job:

- **`client.py`** only knows how to call `responses.create` /
  `responses.retrieve` / `responses.cancel` and translate SDK exceptions
  into `ResearchAPIError` / `ResearchTimeoutError`.
- **`research_service.py`** only knows Deep Research *workflows* (it never
  imports `openai` directly) and returns plain `ResearchResult` objects.
- **`cli.py`** only knows how to parse arguments and print results — it's a
  thin front end. You could add a Flask/FastAPI front end alongside it by
  reusing `DeepResearchService` unchanged.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then edit .env and add OPENAI_API_KEY
```

## Usage

### One-shot research

```bash
python main.py research "Research the economic impact of semaglutide on global healthcare systems."
```

Restrict to web search only (skips the default code interpreter tool):

```bash
python main.py research "Latest developments in quantum computing." --web-only
```

Add a trusted internal MCP server as a data source:

```bash
python main.py research "Summarize our closed/lost sales opportunities." \
    --with-mcp --mcp-url https://mycompany.com/mcp --mcp-label crm \
    --mcp-require-approval never
```

Search over an internal document corpus with file_search, saving the report:

```bash
python main.py research "What do our internal docs say about pricing?" \
    --vector-store vs_abc123 --save outputs/pricing_report.md
```

### Real-time streaming

Prints text as it streams, prints tool-call events (web search / code
interpreter / MCP calls) inline, and saves the final report to `outputs/`:

```bash
python main.py stream "AI chip market trends" --save outputs/ai_chip_report.md
```

### Plan -> refine -> approve

```bash
# 1. Ask a lightweight model to clarify the request
python main.py plan "Research Google TPUs vs competitor hardware."
# -> prints clarifying questions and a Response ID

# 2. Answer / refine as many times as you like
python main.py refine <response_id> "Focus on the last 3 years, include power efficiency."

# 3. Rewrite the conversation into a brief and run the actual deep research
python main.py approve <response_id> --save outputs/final_report.md
```

### Cancelling a background task

```bash
python main.py cancel <response_id>
```

## Differences from the Gemini version

The two providers' APIs are not shaped the same way. Rather than fake
feature parity, each concept below was adapted to what OpenAI's Responses
API actually supports:

| Gemini concept | OpenAI equivalent used here |
|---|---|
| `collaborative_planning=True/False` flag | No such flag exists. `plan`/`refine`/`approve` instead implement OpenAI's own documented pattern: a lightweight model (`gpt-4.1` by default) clarifies the request, then rewrites the conversation into a research brief, which is then run through the deep research model. Conversation state is threaded with `previous_response_id`, the Responses API's analogue of Gemini's `previous_interaction_id`. |
| `visualization="auto"` (base64 charts/infographics returned inline) | Not part of the documented Deep Research tool set. The model can still write and run analysis code via `code_interpreter` and cite sources, but charts aren't returned as inline base64 images the way Gemini's agent does. This app surfaces citations and a tool-call trace (web search / code interpreter / MCP calls) instead. |
| `agent="deep-research-preview-04-2026"` / `-max-` | `model="o3-deep-research"` (quality) / `"o4-mini-deep-research"` (speed), configurable via `OPENAI_DEEP_RESEARCH_MODEL` / `OPENAI_FAST_DEEP_RESEARCH_MODEL`. |
| Streaming reconnect via `last_event_id` | Streaming reconnect via the event's `sequence_number`, passed back as `starting_after` on `responses.retrieve(..., stream=True, starting_after=cursor)`. Whether or not the stream reconnects cleanly, this app always finishes with one plain `retrieve` call so the final text/citations/tool-calls are authoritative rather than assembled purely from stream deltas. |
| MCP servers, tool restriction | Supported directly: `{"type": "mcp", "server_label": ..., "server_url": ..., "require_approval": ...}`. Note OpenAI's MCP tool requires per-call approval by default; set `require_approval="never"` only for servers you trust, since this CLI does not implement an approval hand-off loop. |
| File Search over private sources | Supported directly via `{"type": "file_search", "vector_store_ids": [...]}`. |

## Error handling

All application errors derive from `app.exceptions.DeepResearchAppError`:

| Exception               | Raised when                                                   |
|--------------------------|----------------------------------------------------------------|
| `ConfigurationError`     | `OPENAI_API_KEY` missing, or a numeric env var is malformed    |
| `ResearchAPIError`       | The SDK call fails, or a response ends with status `failed`/`cancelled` |
| `ResearchTimeoutError`   | Polling exceeds `POLL_TIMEOUT_SECONDS`                          |
| `PlanningError`          | `refine`/`approve` called without a valid response id, or the rewrite step produced no brief |

The CLI catches this hierarchy at the top level, logs a clean message, and
exits with a non-zero status code instead of printing a stack trace.

## Extending

- **Web UI**: import `DeepResearchService` in a FastAPI/Flask app; it has no
  CLI or `print()` dependencies.
- **Different agent**: pass `agent="o4-mini-deep-research"` to any service
  method for faster/cheaper runs, or set `OPENAI_DEEP_RESEARCH_MODEL` in `.env`.
- **More tools**: extend `models.ToolSpec` / pass additional `ToolSpec`
  instances to `run_research(tools=[...])`.
- **Webhooks**: OpenAI supports notifying a webhook when a background
  response completes instead of polling — not wired up here, but
  `client.py` is the place to add it if you need it.
