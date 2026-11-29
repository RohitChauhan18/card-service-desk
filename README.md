# Card Service Desk

A React banking assistant that answers questions using supplied policy and synthetic account data. It cites its evidence, creates service requests, and saves conversations locally.

[Watch the narrated demo and architecture walkthrough (MP4)](Card-Service-Desk-Demo.mp4)

## Architecture

```mermaid
flowchart LR
    UI[React] <--> API[FastAPI] --> Graph[LangGraph]
    API <--> History[(SQLite history)]
    Graph --> Search[BM25 and Chroma] --> Policy[Policy Markdown]
    Graph --> Tools[Account and request tools] --> Data[Account JSON and SQLite receipts]
    Graph --> Trace[JSONL traces]
```

## Execution flow

1. FastAPI restores the customer's thread. LangGraph handles greetings directly.
2. Banking turns look up the account and combine keyword and vector rankings. Rules handle intent by default. An optional classifier falls back to those rules on failure.
3. Python checks citations and policy precedence. It checks the selected customer before account lookup and requires a clear request or report for service actions. FastAPI streams progress and saves the validated reply.

## Tool design and usage

| Tool | Behavior |
| --- | --- |
| `get_account_state(customer_id)` | Reads the synthetic record. Retries the simulated timeout once, then reports that account verification is temporarily unavailable. |
| `raise_service_request(customer_id, category, summary)` | Accepts governed queues. Returns the request ID, queue, and SLA in hours. Retries reuse the saved SQLite receipt. |

[Supplied tool contracts](02_GenAI_LLM_Engineer/data/tools.md)

## Key design decisions

- **Grounding.** The demo and evaluator share a graph. Python reads supported values from cited passages and checks evidence against the index and tool output. Draft notes stay out of the index.
- **Observability.** The UI shows retrieval, tools, and failures. Local reports include prompt version, latency, and tokens. A two-turn Qwen2.5 1.5B Ollama demo records model use and simulated fallback. With local weights, provider fees are zero and compute is separate. [Model and cost report](02_GenAI_LLM_Engineer/reports/model-demo.json)
- **Scaling.** Cache retrieval per index version. A local 12-request check compares one and four workers. At 100× corpus size, apply tenant filters before ranking, isolate cache keys, and bound concurrency. [Concurrency report](02_GenAI_LLM_Engineer/reports/concurrency.json)

## Architecture trade-offs

| Choice | Benefit | Trade-off |
| --- | --- | --- |
| LangGraph with an optional LLM classifier | Explicit workflow branches make policy checks, tool calls, and fallback easy to trace. | New intents and combinations need workflow changes. A credit review combined with another action still needs clarification. |
| BM25 + Chroma | Keyword search handles policy terms and IDs, while vector search helps with paraphrases. | Two rankings add indexing and tuning work. A retrieval miss can still prevent an answer. |
| Policy-derived values and structured claims | Decisions can cite the passages and account fields they use. | Policy wording changes can break extraction. Test format changes alongside numerical updates. |
| Local Ollama and SQLite | Local inference avoids per-token provider fees, and SQLite supports atomic request writes and retries. | Inference consumes host resources, and SQLite serializes writes. A multi-instance deployment would need shared storage and tenant isolation. |

## Trade-offs and limitations

The local demo uses synthetic accounts and excludes production authentication and credit approvals because the fixtures and time box support service workflows. Both embedding modes passed **38 of 39 cases**, including all 12 original cases. Clear service actions get individual receipts in one transaction. A credit review combined with another action still requires clarification. With another day, I'd test unseen paraphrases and changed policy formats, where I least trust current behavior. [Combined CSV](02_GenAI_LLM_Engineer/evaluation/eval_seed.csv) · [Results](02_GenAI_LLM_Engineer/reports/evaluation.json) · [Traces](02_GenAI_LLM_Engineer/reports/minilm/traces.jsonl)

## Setup and run

From the repository root, use Python 3.12 and Node 24 with pnpm.

```console
cd 02_GenAI_LLM_Engineer
python -m pip install -r requirements.txt
pnpm --dir frontend install --frozen-lockfile
pnpm --dir frontend build
python -m uvicorn banking.api:app --port 8501
```

Try **Annual fee**, then ask “How much was I short?” Use **Test a failure** to demo retry or fallback. [Open the demo](http://127.0.0.1:8501/) · [API docs](http://127.0.0.1:8501/docs)

For optional model configuration, copy `.env.example` to `.env` in `02_GenAI_LLM_Engineer` and set the values for your provider. Leaving both values blank uses the built-in intent rules when no model is configured in your shell.

Set `BANKING_EMBEDDINGS=concept` to skip the first-run MiniLM download. Add `GEMINI_API_KEY` to the ignored `02_GenAI_LLM_Engineer/.env` and restart to enable Gemini 3.8 Flash. An explicit `BANKING_MODEL` overrides that default and can select `gemini:MODEL`, `openai:MODEL` with `OPENAI_API_KEY`, or a local Ollama model. Use synthetic questions with hosted providers.

For local inference, start Ollama and run `ollama pull qwen2.5:1.5b`. Add `BANKING_MODEL=qwen2.5:1.5b` to the project’s `.env` and restart FastAPI. The backend calls Ollama on `127.0.0.1:11434` without an API key. A shell-level `BANKING_MODEL` takes precedence.

```console
python -m unittest discover -s tests -v
python evaluate.py
python evaluate.py --embeddings minilm --out ci-results/minilm
```

To reproduce the checked-in MiniLM report, run this with the local Ollama model used for that report available.

```console
python evaluate.py --model card-qwen-local --embeddings minilm --out reports/minilm
```
