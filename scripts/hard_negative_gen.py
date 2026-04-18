import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
PROMPT_DIR = SCRIPT_DIR.parent / "prompts"


def load_prompt(name: str) -> str:
    path = PROMPT_DIR / name
    if not path.exists():
        print(f"ERROR: Prompt file not found: {path}", file=sys.stderr)
        sys.exit(1)
    return path.read_text().strip()


def load_samples(args) -> list[dict]:
    """Load samples from HuggingFace or local JSONL."""
    if args.from_hf:
        from datasets import load_dataset

        ds = load_dataset(args.from_hf, args.hf_config, split=args.hf_split)
        samples = []
        for row in ds:
            if row["user_utterance"] is None or row["interference_utterance"] is None:
                continue
            samples.append({
                "unique_id": row["unique_id"],
                "taxonomy_top": row["taxonomy_top"],
                "taxonomy_sub": row["taxonomy_sub"],
                "taxonomy_timing": row["taxonomy_timing"],
                "user_utterance": row["user_utterance"],
                "interference_utterance": row["interference_utterance"],
            })
        print(f"Loaded {len(samples)} samples from HF: {args.from_hf} ({args.hf_config}/{args.hf_split})")
        return samples
    else:
        input_path = Path(args.input)
        samples = [json.loads(line) for line in input_path.read_text().strip().split("\n")]
        print(f"Loaded {len(samples)} samples from {input_path}")
        return samples


def filter_for_ambiguity(sample: dict, client, model: str, prompt_template: str) -> dict:
    """Check if the concatenated text is ambiguous enough to be a hard negative."""
    combined = f"{sample['user_utterance']} {sample['interference_utterance']}"
    prompt = prompt_template.format(combined_text=combined)

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=256,
        temperature=0.0,
    )
    text = response.choices[0].message.content
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return {"analysis_case": "PARSE_ERROR", "reasoning": text[:200]}


def synthesize_single_speaker(
    user_text: str,
    interference_text: str,
    reference_audio_path: str,
    output_path: str,
    overlap_sec: float = -0.5,
    sr: int = 24000,
):
    """
    Re-synthesize both utterances in a single speaker's voice using Chatterbox TTS,
    then concatenate with overlap.
    """
    from chatterbox.tts import ChatterboxTTS

    model = ChatterboxTTS.from_pretrained(device="cuda")

    user_wav = model.generate(user_text, audio_prompt_path=reference_audio_path)
    interf_wav = model.generate(interference_text, audio_prompt_path=reference_audio_path)

    if hasattr(user_wav, "numpy"):
        user_wav = user_wav.squeeze().numpy()
    if hasattr(interf_wav, "numpy"):
        interf_wav = interf_wav.squeeze().numpy()

    overlap_samples = int(abs(overlap_sec) * sr)
    if overlap_sec < 0:
        silence = np.zeros(overlap_samples)
        combined = np.concatenate([user_wav, silence, interf_wav])
    else:
        if overlap_samples > 0 and overlap_samples < min(len(user_wav), len(interf_wav)):
            fade_out = np.linspace(1, 0, overlap_samples)
            fade_in = np.linspace(0, 1, overlap_samples)
            user_wav[-overlap_samples:] *= fade_out
            interf_wav[:overlap_samples] *= fade_in
            overlap_region = user_wav[-overlap_samples:] + interf_wav[:overlap_samples]
            combined = np.concatenate([
                user_wav[:-overlap_samples], overlap_region, interf_wav[overlap_samples:]
            ])
        else:
            combined = np.concatenate([user_wav, interf_wav])

    sf.write(output_path, combined, sr)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Generate speaker-aware hard negatives")
    parser.add_argument("--input", default=None, help="Input JSONL with user/interference utterances")
    parser.add_argument("--from_hf", default=None, help="HuggingFace dataset name")
    parser.add_argument("--hf_config", default="TPI-Train", help="HF dataset config name")
    parser.add_argument("--hf_split", default="train", help="HF dataset split")
    parser.add_argument("--output", required=True, help="Output directory for hard negative audio + metadata")
    parser.add_argument("--reference_dir", required=True, help="Directory containing reference speaker WAV files")
    parser.add_argument("--filter_model", default="gpt-4o-mini", help="LLM for Janus filtering (e.g. gpt-4o-mini, Qwen/Qwen3-235B-A22B-Instruct)")
    parser.add_argument("--api_base", default="http://localhost:8000/v1", help="API base URL for filtering LLM")
    parser.add_argument("--overlap_mean", type=float, default=-0.5, help="Mean overlap in seconds")
    parser.add_argument("--overlap_std", type=float, default=0.1, help="Std of overlap in seconds")
    parser.add_argument("--sr", type=int, default=24000, help="Sample rate")
    parser.add_argument("--skip_filter", action="store_true", help="Skip Janus filtering step")
    args = parser.parse_args()

    if not args.input and not args.from_hf:
        parser.error("Either --input or --from_hf is required")

    import random

    from openai import OpenAI

    janus_prompt = load_prompt("janus_filter.txt")
    print(f"Loaded Janus filter prompt from {PROMPT_DIR / 'janus_filter.txt'}")

    client = OpenAI(base_url=args.api_base, api_key="not-needed")
    samples = load_samples(args)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    ref_voices = sorted(Path(args.reference_dir).glob("*.wav"))
    if not ref_voices:
        print(f"ERROR: No .wav files found in {args.reference_dir}", file=sys.stderr)
        sys.exit(1)
    print(f"Found {len(ref_voices)} reference voices")

    metadata = []
    for i, sample in enumerate(samples):
        uid = sample.get("unique_id", str(i))

        if not args.skip_filter:
            filter_result = filter_for_ambiguity(sample, client, args.filter_model, janus_prompt)
            if filter_result.get("analysis_case") != "POSSIBLE":
                continue

        ref_voice = random.choice(ref_voices)
        overlap = np.random.normal(args.overlap_mean, args.overlap_std)
        output_path = output_dir / f"{uid}.wav"

        try:
            synthesize_single_speaker(
                user_text=sample["user_utterance"],
                interference_text=sample["interference_utterance"],
                reference_audio_path=str(ref_voice),
                output_path=str(output_path),
                overlap_sec=overlap,
                sr=args.sr,
            )
        except Exception as e:
            print(f"  [WARN] Sample {uid}: TTS error: {e}", file=sys.stderr)
            continue

        meta_entry = {
            **sample,
            "hard_negative_audio": str(output_path),
            "reference_voice": ref_voice.name,
            "overlap_sec": float(overlap),
            "analysis_case": "POSSIBLE",
        }
        metadata.append(meta_entry)

        if (i + 1) % 50 == 0:
            print(f"  Generated {len(metadata)} hard negatives from {i + 1} samples")

    meta_path = output_dir / "metadata.jsonl"
    with open(meta_path, "w") as f:
        for entry in metadata:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"Done. Generated {len(metadata)} hard negatives.")
    print(f"Audio: {output_dir}/")
    print(f"Metadata: {meta_path}")


if __name__ == "__main__":
    main()
