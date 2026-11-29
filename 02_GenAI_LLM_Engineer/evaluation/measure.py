import argparse
import json
import math
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen
from uuid import uuid4

QUESTIONS = (
    ("What is the foreign currency markup?", "3.5%"),
    ("Was my annual fee waived?", "400,000"),
)


def call(base_url, question, *, fault="normal", conversation_id=None):
    request = Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps({"customer_id": "CUST-2000", "question": question, "fault": fault,
                         "conversation_id": conversation_id}).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = perf_counter()
    with urlopen(request, timeout=30) as response:
        result = json.load(response)
    result["client_latency_ms"] = round((perf_counter() - started) * 1000, 2)
    if result["response"]["outcome"] != "answer":
        raise RuntimeError(f"Sample request failed: {result['response']['outcome']}")
    return result


def measure_concurrency(base_url):
    def sample(index):
        return call(base_url, QUESTIONS[index % len(QUESTIONS)][0])["client_latency_ms"]

    sample(0)
    sample(1)
    result = []
    for workers in (1, 4):
        started = perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            latencies = sorted(pool.map(sample, range(12)))
        elapsed = perf_counter() - started
        result.append({
            "workers": workers,
            "successful_requests": len(latencies),
            "elapsed_s": round(elapsed, 2),
            "requests_per_s": round(len(latencies) / elapsed, 2),
            "p50_ms": round(statistics.median(latencies), 2),
            "p95_ms": latencies[math.ceil(0.95 * len(latencies)) - 1],
        })
    return {"conditions": "Local FastAPI, warm retrieval cache, two read-only questions, 12 requests per run. "
                           "Account latency and periodic timeout are simulated.",
            "runs": result}


def measure_model(base_url, input_rate, output_rate, model_label):
    results = []
    conversation_id = str(uuid4())
    for question, expected in QUESTIONS:
        sample = call(base_url, question, conversation_id=conversation_id)
        trace = sample["trace"]
        if not any(event.get("engine") in {"gemini", "openai", "local_model"} for event in trace["events"]):
            raise RuntimeError("No successful primary model call was observed")
        if expected not in " ".join(claim["text"] for claim in sample["response"]["claims"]):
            raise RuntimeError("The answer did not contain the expected grounded figure")
        results.append({"question": question, **sample})
    fallback = call(base_url, QUESTIONS[0][0], fault="model_down")
    if not any(event.get("engine") == "rules_fallback" for event in fallback["trace"]["events"]):
        raise RuntimeError("No fallback was observed")
    inputs = sum(result["trace"]["input_tokens"] for result in results)
    outputs = sum(result["trace"]["output_tokens"] for result in results)
    return {
        "model": model_label,
        "turns": results,
        "simulated_outage": fallback,
        "conversation_cost": {
            "input_tokens": inputs, "output_tokens": outputs,
            "input_usd_per_million": input_rate, "output_usd_per_million": output_rate,
            "estimated_provider_usd": (inputs * input_rate + outputs * output_rate) / 1_000_000,
            "note": "Zero rates apply to the locally hosted model. Host compute is separate.",
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["concurrency", "model"])
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-label", default="Configured classifier")
    parser.add_argument("--input-usd-per-million", type=float, default=0)
    parser.add_argument("--output-usd-per-million", type=float, default=0)
    args = parser.parse_args()
    if args.mode == "concurrency":
        report = measure_concurrency(args.url)
    else:
        report = measure_model(args.url, args.input_usd_per_million, args.output_usd_per_million, args.model_label)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
