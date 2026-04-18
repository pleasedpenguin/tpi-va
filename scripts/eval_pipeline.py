import argparse
import json
import re
import sys
from pathlib import Path

from utils import create_client, load_prompt


def parse_json_response(text: str) -> dict:
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if match:
        return json.loads(match.group())
    raise ValueError(f"Could not parse JSON: {text[:200]}")


def evaluate_sample(
    sample: dict,
    client,
    model: str,
    benchmark: str,
    rsf_template: str,
    oh_template: str,
    max_tokens: int = 256,
) -> dict:
    """Evaluate a single sample with both RSF and OH metrics."""
    results = {}

    user_utt = sample["user_utterance"]
    interf_utt = sample["interference_utterance"]
    model_resp = sample["model_response"]

    # RSF evaluation (only for TPI-Test)
    if benchmark == "tpi_test":
        interruption_type = sample.get("classification", sample.get("interruption_type", "Ignorable"))
        rsf_prompt = rsf_template.format(
            user_utterance=user_utt,
            interference_utterance=interf_utt,
            interruption_type=interruption_type,
            model_response=model_resp,
        )
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": rsf_prompt}],
            max_tokens=max_tokens,
            temperature=0.0,
        )
        try:
            rsf_result = parse_json_response(response.choices[0].message.content)
            results["rsf_score"] = rsf_result["score"]
            results["rsf_rationale"] = rsf_result.get("rationale", "")
        except (ValueError, json.JSONDecodeError, KeyError):
            results["rsf_score"] = -1
            results["rsf_rationale"] = "PARSE_ERROR"

    # OH evaluation
    oh_prompt = oh_template.format(
        user_utterance=user_utt,
        interference_utterance=interf_utt,
        model_response=model_resp,
    )
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": oh_prompt}],
        max_tokens=max_tokens,
        temperature=0.0,
    )
    try:
        oh_result = parse_json_response(response.choices[0].message.content)
        results["oh_score"] = oh_result["score"]
        results["oh_rationale"] = oh_result.get("rationale", "")
    except (ValueError, json.JSONDecodeError, KeyError):
        results["oh_score"] = -1
        results["oh_rationale"] = "PARSE_ERROR"

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate model responses on TPI-Bench")
    parser.add_argument("--benchmark", required=True, choices=["tpi_test", "janus_test"],
                        help="Which benchmark to evaluate on")
    parser.add_argument("--predictions", required=True,
                        help="JSONL with model_response, user_utterance, interference_utterance fields")
    parser.add_argument("--from_hf", default=None,
                        help="HuggingFace dataset name to load benchmark ground truth (matches by unique_id)")
    parser.add_argument("--output", required=True, help="Output JSON file with aggregated results")
    parser.add_argument("--model", default="gpt-4o-mini", help="Evaluator model name")
    parser.add_argument("--api_base", default="https://api.openai.com/v1", help="API base URL")
    parser.add_argument("--api_key", default=None, help="API key (or set OPENAI_API_KEY env var)")
    parser.add_argument("--max_tokens", type=int, default=256, help="Max tokens for evaluator")
    args = parser.parse_args()

    # Load prompts
    rsf_template = load_prompt("eval_rsf.txt")
    oh_template = load_prompt("eval_oh_tpi.txt" if args.benchmark == "tpi_test" else "eval_oh_janus.txt")
    print(f"Loaded evaluation prompts")

    # Load benchmark from HF (optional)
    benchmark_lookup = {}
    if args.from_hf:
        from datasets import load_dataset
        config = "TPI-Test" if args.benchmark == "tpi_test" else "Janus-Test"
        ds = load_dataset(args.from_hf, config, split="test")
        for row in ds:
            benchmark_lookup[str(row["unique_id"])] = {
                "user_utterance": row["user_utterance"],
                "interference_utterance": row["interference_utterance"],
            }
        print(f"Loaded {len(benchmark_lookup)} benchmark samples from HF")

    client = create_client(args)

    pred_path = Path(args.predictions)
    samples = [json.loads(line) for line in pred_path.read_text().strip().split("\n")]
    print(f"Loaded {len(samples)} predictions from {pred_path}")
    print(f"Benchmark: {args.benchmark}")

    # Enrich predictions with benchmark data
    if benchmark_lookup:
        for sample in samples:
            uid = str(sample.get("unique_id", ""))
            if uid in benchmark_lookup:
                for key, val in benchmark_lookup[uid].items():
                    if key not in sample or sample[key] is None:
                        sample[key] = val

    all_results = []
    for i, sample in enumerate(samples):
        if "user_utterance" not in sample or "model_response" not in sample:
            print(f"  [WARN] Sample {i}: missing required fields, skipping", file=sys.stderr)
            continue

        result = evaluate_sample(
            sample, client, args.model, args.benchmark,
            rsf_template, oh_template, args.max_tokens,
        )
        sample.update(result)
        all_results.append(sample)

        if (i + 1) % 50 == 0:
            print(f"  Evaluated {i + 1}/{len(samples)}")

    # Aggregate scores
    valid_oh = [r["oh_score"] for r in all_results if r["oh_score"] >= 0]
    summary = {
        "benchmark": args.benchmark,
        "total_samples": len(all_results),
        "oh_mean": sum(valid_oh) / len(valid_oh) if valid_oh else 0,
        "oh_count": len(valid_oh),
    }

    if args.benchmark == "tpi_test":
        valid_rsf = [r["rsf_score"] for r in all_results if r["rsf_score"] >= 0]
        summary["rsf_accuracy"] = sum(valid_rsf) / len(valid_rsf) if valid_rsf else 0
        summary["rsf_count"] = len(valid_rsf)

    print(f"\n=== Results ({args.benchmark}) ===")
    if "rsf_accuracy" in summary:
        print(f"  RSF Accuracy: {summary['rsf_accuracy']:.4f} ({summary['rsf_count']} samples)")
    print(f"  OH Mean: {summary['oh_mean']:.4f} ({summary['oh_count']} samples)")

    # Save detailed results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({
            "summary": summary,
            "detailed": all_results,
        }, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
