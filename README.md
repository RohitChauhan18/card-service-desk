# Card Service Desk

A React banking assistant that answers questions using supplied policy and synthetic account data. It cites its evidence, creates service requests, and saves conversations locally.

[Watch the narrated demo and architecture walkthrough (MP4)](Card-Service-Desk-Demo.mp4)

## Search benchmarks

Both modes use the same 39 synthetic cases without a hosted language model. The top-five retrieval checks cover 26 cases.

| Search mode | Cases passed | Expected documents found | Cited passages found |
| --- | ---: | ---: | ---: |
| Concept vectors | 38/39 (97.4%) | 22/28 | 24/38 |
| MiniLM | 38/39 (97.4%) | 21/28 | 21/38 |

Both modes asked for clarification on NEW-27 instead of opening two service requests. These results describe this test set only. The reports linked below predate the switch to in-memory cosine search.

## Architecture

```mermaid
flowchart LR
    UI[React] <--> API[FastAPI]
    API <--> History[(SQLite history)]
    API --> Graph[LangGraph]
    Graph --> Account[Account lookup]
    Graph --> Search[BM25 and in-memory cosine search] --> Policy[Policy Markdown]
    Account --> Plan[Qwen plans from recent turns and evidence]
    Search --> Plan
    Plan --> Verify[Python verifies evidence and authorizes actions]
    Verify --> Requests[Service request tool]
    Verify --> Draft[Qwen drafts eligible read-only answers]
    Draft --> Check[Grounding checks and up to two retries]
    Graph --> Trace[JSONL traces]
```

## Execution flow

1. FastAPI restores up to three recent turns from the selected customer's conversation. LangGraph handles greetings and simple help directly.
2. Banking turns look up the account and search policies with BM25 and in-memory cosine search. A short follow-up can use a relevant recent turn to improve the search.
3. Local Qwen uses the question, recent turns, and evidence to propose an answer, clarification, or action. Credit-limit reviews also get a proposed policy rule and citation. Python verifies the applicable policy, calculations, and authorization before any service request.
4. For eligible read-only turns, Qwen drafts the reply. The workflow can revise a rejected draft up to twice using the same evidence, then shows the verified cited claims if drafting fails. FastAPI streams progress and saves the reply.

## Tool design and usage

| Tool | Behavior |
| --- | --- |
| `get_account_state(customer_id)` | Reads the synthetic record. Retries the simulated timeout once, then reports that account verification is temporarily unavailable. |
| `raise_service_request(customer_id, category, summary)` | Accepts governed queues. Returns the request ID, queue, and SLA in hours. Retries reuse the saved SQLite receipt. |

[Supplied tool contracts](02_GenAI_LLM_Engineer/data/tools.md)

## Key design decisions

- **Grounding.** The demo and evaluator share a graph. Python reads supported values from cited passages and checks evidence against the index and tool output. Draft notes stay out of the index.
- **Conversation planning.** Local Ollama receives the current question, up to three recent turns, and retrieved policy excerpts. It proposes an answer, clarification, or action. Python checks the plan against explicit intent and policy before answering or making a write. Without local Ollama, the existing intent rules and supported follow-ups remain available.
- **Credit-limit policy interpretation.** Local Qwen proposes a rule and a citation from selected policy passages and account facts. Python verifies policy precedence, account dates, and mandatory restrictions before declining or referring. The trace records whether the proposal agreed with the verified result.
- **Final replies.** Local Qwen can restate verified facts and focus on the part asked about. Figure checks and a separate groundedness check screen paraphrases. A rejected or unavailable draft falls back to the original cited claims.
- **Retrieval checks.** Short follow-ups can use the most relevant recent turn to resolve references. The evaluation reports expected document coverage and exact cited-passage overlap in the top five separately from answer accuracy.
- **Observability.** The UI shows retrieval, tools, and failures. Local reports include prompt version, latency, and tokens. A two-turn Qwen2.5 1.5B Ollama demo records model use and simulated fallback. With local weights, provider fees are zero and compute is separate. [Model and cost report](02_GenAI_LLM_Engineer/reports/model-demo.json)
- **Scaling.** Cache retrieval per index version. A local 12-request check compares one and four workers. At 100× corpus size, apply tenant filters before ranking, isolate cache keys, and bound concurrency. [Concurrency report](02_GenAI_LLM_Engineer/reports/concurrency.json)

## Search benchmarks

Both modes use the same 39 synthetic cases without a hosted language model. The top-five retrieval checks cover 26 cases.

| Search mode | Cases passed | Expected documents found | Cited passages found |
| --- | ---: | ---: | ---: |
| Concept vectors | 38/39 (97.4%) | 22/28 | 24/38 |
| MiniLM | 38/39 (97.4%) | 21/28 | 21/38 |

Both modes asked for clarification on NEW-27 instead of opening two service requests. These results describe this test set only. The reports linked below predate the switch to in-memory cosine search.

## Architecture trade-offs

| Choice | Benefit | Trade-off |
| --- | --- | --- |
| LangGraph with an optional local LLM planner | Explicit workflow branches make policy checks, tool calls, and fallback easy to trace. | New intents and combinations need workflow changes. A credit review combined with another action still needs clarification. |
| BM25 + in-memory cosine search | Keyword search handles policy terms and IDs, while vector search helps with paraphrases. | Two rankings add indexing and tuning work. A retrieval miss can still prevent an answer. |
| Policy-derived values and structured claims | Decisions can cite the passages and account fields they use. | Policy wording changes can break extraction. Test format changes alongside numerical updates. |
| Local Ollama and SQLite | Local inference avoids per-token provider fees, and SQLite supports atomic request writes and retries. | Inference consumes host resources, and SQLite serializes writes. A multi-instance deployment would need shared storage and tenant isolation. |

## Trade-offs and limitations

The local demo uses synthetic accounts and excludes production authentication and credit approvals because the fixtures and time box support service workflows. Before the in-memory search change, both embedding modes passed **38 of 39 cases**, including all 12 original cases. Clear service actions get individual receipts in one transaction. A credit review combined with another action still requires clarification. The latest local test run also passed **31 of 31 additional chat scenarios**, **40 of 40 account checks** across the ten demo customers, and **14 of 14 API tests**. In the Qwen + MiniLM evaluation, the top five results contained **21 of 28 expected document references** and **21 of 38 cited passages** across the measured cases. With another day, I'd improve retrieval on the missed policy passages and test unseen paraphrases and changed policy formats. [Combined CSV](02_GenAI_LLM_Engineer/evaluation/eval_seed.csv) · [Results](02_GenAI_LLM_Engineer/reports/evaluation.json) · [Traces](02_GenAI_LLM_Engineer/reports/minilm/traces.jsonl)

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

To compare against the historical MiniLM report, run this with the local Ollama model used for that report available.

```console
python evaluate.py --model card-qwen-local --embeddings minilm --out reports/minilm
```
