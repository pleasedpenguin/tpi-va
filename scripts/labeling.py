import argparse
import json
import re
import sys
from pathlib import Path

from utils import add_common_args, create_client, load_prompt, load_samples


def build_messages(sample: dict, prompt_template: str) -> list[dict]:
    prompt = prompt_template.format(
        user_utterance=sample["user_utterance"],
        interference_utterance=sample["interference_utterance"],
        taxonomy_top=sample.get("taxonomy_top", "unknown"),
        taxonomy_sub=sample.get("taxonomy_sub", "unknown"),
        taxonomy_timing=sample.get("taxonomy_timing", "unknown"),
    )
    return [{"role": "user", "content": prompt}]


def parse_response(text: str) -> dict:
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if match:
        return json.loads(match.group())
    raise ValueError(f"Could not parse JSON from response: {text[:200]}")


def main():
    parser = argparse.ArgumentParser(description="Classify TPI as Actionable or Ignorable")
    add_common_args(parser)
    parser.add_argument("--output", required=True, help="Output JSONL file with classification added")
    parser.add_argument("--max_tokens", type=int, default=256, help="Max tokens for generation")
    parser.add_argument("--prompt_file", default=None, help="Override prompt file path")
    args = parser.parse_args()

    if args.prompt_file:
        prompt_template = Path(args.prompt_file).read_text().strip()
    else:
        prompt_template = load_prompt("classification.txt")

    client = create_client(args)
    samples = load_samples(args)
    output_path = Path(args.output)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as fout:
        for i, sample in enumerate(samples):
            messages = build_messages(sample, prompt_template)
            response = client.chat.completions.create(
                model=args.model,
                messages=messages,
                max_tokens=args.max_tokens,
                temperature=0.0,
            )
            text = response.choices[0].message.content
            try:
                result = parse_response(text)
                sample["classification"] = result["classification"]
                sample["classification_reasoning"] = result.get("reasoning", "")
            except (ValueError, json.JSONDecodeError) as e:
                print(f"  [WARN] Sample {i}: parse error: {e}", file=sys.stderr)
                sample["classification"] = "PARSE_ERROR"
                sample["classification_reasoning"] = text[:500]

            fout.write(json.dumps(sample, ensure_ascii=False) + "\n")

            if (i + 1) % 100 == 0:
                print(f"  Processed {i + 1}/{len(samples)}")

    print(f"Done. Output written to {output_path}")


if __name__ == "__main__":
    main()
