import json
import os
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PROMPT_DIR = SCRIPT_DIR.parent / "prompts"


def load_prompt(name: str) -> str:
    """Load a prompt template from prompts/ directory."""
    path = PROMPT_DIR / name
    if not path.exists():
        print(f"ERROR: Prompt file not found: {path}", file=sys.stderr)
        print("Make sure prompts/ directory exists with the required .txt files.", file=sys.stderr)
        sys.exit(1)
    return path.read_text().strip()


def create_client(args):
    """Create an OpenAI-compatible client based on args."""
    from openai import OpenAI

    api_key = getattr(args, "api_key", None) or os.environ.get("OPENAI_API_KEY", "not-needed")
    api_base = getattr(args, "api_base", "http://localhost:8000/v1")

    return OpenAI(base_url=api_base, api_key=api_key)


def add_common_args(parser):
    """Add common arguments shared across all pipeline scripts."""
    parser.add_argument("--model", default="gpt-4o-mini", help="Model name (e.g. gpt-4o-mini, Qwen/Qwen3-235B-A22B-Instruct)")
    parser.add_argument("--api_base", default="https://api.openai.com/v1", help="OpenAI-compatible API base URL")
    parser.add_argument("--api_key", default=None, help="API key (or set OPENAI_API_KEY env var)")

    # Data source: HF or local
    parser.add_argument("--input", default=None, help="Input JSONL file (local)")
    parser.add_argument("--from_hf", default=None, help="HuggingFace dataset name (e.g. pleasedpenguin/tpi-va-corpus)")
    parser.add_argument("--hf_config", default="TPI-Train", help="HF dataset config name")
    parser.add_argument("--hf_split", default="train", help="HF dataset split")


def load_samples(args) -> list[dict]:
    """Load samples from HuggingFace or local JSONL."""
    if args.from_hf:
        from datasets import load_dataset

        ds = load_dataset(args.from_hf, args.hf_config, split=args.hf_split)
        samples = []
        for row in ds:
            sample = {
                "unique_id": row["unique_id"],
                "taxonomy_top": row["taxonomy_top"],
                "taxonomy_sub": row["taxonomy_sub"],
                "taxonomy_timing": row["taxonomy_timing"],
                "user_utterance": row["user_utterance"],
                "interference_utterance": row["interference_utterance"],
            }
            # Preserve extra fields if present
            for key in row:
                if key not in sample and key != "audio":
                    sample[key] = row[key]
            samples.append(sample)
        print(f"Loaded {len(samples)} samples from HF: {args.from_hf} ({args.hf_config}/{args.hf_split})")
        return samples
    elif args.input:
        input_path = Path(args.input)
        samples = [json.loads(line) for line in input_path.read_text().strip().split("\n")]
        print(f"Loaded {len(samples)} samples from {input_path}")
        return samples
    else:
        print("ERROR: Either --input or --from_hf is required", file=sys.stderr)
        sys.exit(1)
