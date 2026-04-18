import argparse
import json
import re
import sys
from pathlib import Path

from utils import add_common_args, create_client, load_prompt, load_samples


def build_messages(sample: dict, actionable_prompt: str, ignorable_prompt: str) -> list[dict]:
    classification = sample.get("classification", "Ignorable")
    is_actionable = classification.lower() in ("nonignorable", "actionable")

    template = actionable_prompt if is_actionable else ignorable_prompt
    prompt = template.format(
        user_utterance=sample["user_utterance"],
        interference_utterance=sample["interference_utterance"],
    )
    return [{"role": "user", "content": prompt}]


def extract_response(text: str) -> str:
    match = re.search(r"\*\*Response:\*\*\s*(.*)", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def main():
    parser = argparse.ArgumentParser(description="Generate VA responses based on classification")
    add_common_args(parser)
    parser.add_argument("--output", required=True, help="Output JSONL with va_response added")
    parser.add_argument("--max_tokens", type=int, default=512, help="Max tokens for generation")
    args = parser.parse_args()

    actionable_prompt = load_prompt("answer_actionable.txt")
    ignorable_prompt = load_prompt("answer_ignorable.txt")
    print(f"Loaded prompts from prompts/")

    client = create_client(args)
    samples = load_samples(args)
    output_path = Path(args.output)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as fout:
        for i, sample in enumerate(samples):
            messages = build_messages(sample, actionable_prompt, ignorable_prompt)
            response = client.chat.completions.create(
                model=args.model,
                messages=messages,
                max_tokens=args.max_tokens,
                temperature=0.7,
            )
            text = response.choices[0].message.content
            sample["va_response"] = extract_response(text)
            sample["strategy_type"] = (
                "actionable" if sample.get("classification", "").lower()
                in ("nonignorable", "actionable") else "ignorable"
            )
            fout.write(json.dumps(sample, ensure_ascii=False) + "\n")

            if (i + 1) % 100 == 0:
                print(f"  Processed {i + 1}/{len(samples)}")

    print(f"Done. Output written to {output_path}")


if __name__ == "__main__":
    main()
