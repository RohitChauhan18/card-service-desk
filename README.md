# Card Service Desk

A React banking assistant that answers questions using supplied policy and synthetic account data. It cites its evidence, creates service requests, and saves conversations locally.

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
3. Python checks citations, resolves policy precedence, and routes service actions. FastAPI streams progress and returns the validated reply after saving it. Each read-only part of a compound query gets its own evidence.

## Tool design and usage

| Tool | Behavior |
| --- | --- |
| `get_account_state(customer_id)` | Reads the synthetic record. Retries the simulated timeout once, then reports that account verification is temporarily unavailable. |
| `raise_service_request(customer_id, category, summary)` | Accepts governed queues. Returns the request ID, queue, and SLA in hours. Retries reuse the saved SQLite receipt. |

[Supplied tool contracts](02_GenAI_LLM_Engineer/data/tools.md)

## Key design decisions

- **Grounding.** The demo and evaluator share a graph. Python reads supported values from cited passages and checks evidence against the index and tool output. Draft notes stay out of the index.
- **Observability.** The UI shows retrieval, tools, and failures. Local reports include prompt version, latency, and tokens. A two-turn Qwen demo verifies model use and simulated fallback. With local weights, provider fees are zero and compute is separate. [Model and cost report](02_GenAI_LLM_Engineer/reports/model-demo.json)
- **Scaling.** Cache retrieval per index version. A local 12-request check compares one and four workers. At 100× corpus size, apply tenant filters before ranking, isolate cache keys, and bound concurrency. [Concurrency report](02_GenAI_LLM_Engineer/reports/concurrency.json)

## Trade-offs and limitations

The local demo uses synthetic accounts and excludes production authentication and credit approvals because the fixtures and time box support service workflows. Both modes passed **31 of 32 cases**, including all 12 original cases. A request for two service actions asks the customer which to do first. With another day, I'd test unseen paraphrases and changed policy formats, where I least trust current behavior. [Combined CSV](02_GenAI_LLM_Engineer/evaluation/eval_seed.csv) · [Results](02_GenAI_LLM_Engineer/reports/evaluation.json) · [Traces](02_GenAI_LLM_Engineer/reports/minilm/traces.jsonl)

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

Set `BANKING_EMBEDDINGS=concept` to skip the first-run MiniLM download. Set `BANKING_MODEL` to an Ollama model name or `openai:MODEL` with `OPENAI_API_KEY`. For llama.cpp, point `OPENAI_BASE_URL` at its local `/v1` endpoint and use the server's model alias. Use synthetic questions.

```console
python -m unittest discover -s tests -v
python evaluate.py
python evaluate.py --embeddings minilm --out reports/minilm
```
