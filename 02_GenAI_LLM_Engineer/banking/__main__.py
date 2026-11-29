import argparse
import json
from datetime import date
from pathlib import Path

from .agent import Agent
from .tools import Tools


def main():
    parser = argparse.ArgumentParser(description="Grounded banking service agent")
    parser.add_argument("customer_id")
    parser.add_argument("question")
    parser.add_argument("--model", help="Local Ollama model, gemini:MODEL, or openai:MODEL")
    parser.add_argument('--stream', action='store_true', help='Emit validated response events as JSON lines')
    parser.add_argument("--db", type=Path, default=Path("requests.sqlite"))
    parser.add_argument("--trace", type=Path, default=Path("trace.jsonl"))
    parser.add_argument("--as-of", type=date.fromisoformat)
    parser.add_argument("--timeout", choices=("periodic", "always", "never"), default="periodic")
    args = parser.parse_args()
    agent = Agent(Tools(args.db, args.timeout), model=args.model,
                  trace_file=args.trace, as_of=args.as_of)
    response = agent.ask(args.customer_id, args.question)
    if args.stream:
        events = [{"event": "outcome", "outcome": response["outcome"], "message": response["message"]}]
        events.extend({"event": "claim", **claim,
                       "sources": {key: response["sources"][key] for key in claim["citations"]}}
                      for claim in response["claims"])
        events.append({"event": "complete", "service_request": response["service_request"],
                       "service_requests": response["service_requests"]})
        for event in events:
            print(json.dumps(event), flush=True)
    else:
        print(json.dumps(response, indent=2))


if __name__ == "__main__":
    main()
