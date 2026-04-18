# Still Between Us? A Dataset and Framework for Third-Party Interruption in Voice Assistants

<p align="center">
  <strong>Dongwook Lee</strong><sup>1</sup> &nbsp;
  <strong>Eunwoo Song</strong><sup>2</sup> &nbsp;
  <strong>Che Hyun Lee</strong><sup>3</sup> &nbsp;
  <strong>Heeseung Kim</strong><sup>4</sup> &nbsp;
  <strong>Sungroh Yoon</strong><sup>1,3,5</sup>
</p>

<p align="center">
  <sup>1</sup>Interdisciplinary Program in Artificial Intelligence, Seoul National University (SNU)<br>
  <sup>2</sup>Department of EE, Yonsei University &nbsp;
  <sup>3</sup>Department of ECE, SNU<br>
  <sup>4</sup>Department of AI, University of Seoul &nbsp;
  <sup>5</sup>AIIS, ASRI, INMC, and ISRC, SNU
</p>

<p align="center">
  🎉 <strong>ACL 2026</strong> 🎉
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=RagjAuCN4M&referrer=%5BAuthor%20Console%5D(%2Fgroup%3Fid%3Daclweb.org%2FACL%2F2026%2FConference%2FAuthors%23your-submissions)"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white" alt="Paper"></a>
  <a href="https://huggingface.co/datasets/pleasedpenguin/tpi-va-corpus"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20 Dataset-TPI--Corpus-yellow" alt="Dataset"></a>
  <a href="https://tpi-va.github.io/"><img src="https://img.shields.io/badge/%F0%9F%8C%90%20 Project%20Page%20%26%20Demo-mediumpurple" alt="Project Page & Demo"></a>
</p>

<p align="center">
  <img src="assets/overview.png" width="85%">
</p>

## Overview

While recent Spoken Language Models (SLMs) have been actively deployed in real-world scenarios, they lack the capability to discern **Third-Party Interruptions (TPI)** from the primary user's ongoing flow, leaving them vulnerable to contextual failures.

<p align="center">
  <img src="assets/failure_example.png" width="85%">
</p>
<p align="center">
  <em>Example of a TPI query sampled from our TPI-Train. Recent spoken language models mistake the third-party interruption for a continuous utterance from the primary speaker, while our model correctly identifies the interruption and responds in a TPI-aware manner.</em>
</p>

We introduce:
- **TPI-Train** (88K instances): A training corpus with speaker-aware hard negatives designed to enforce acoustic cue prioritization for interruption handling.
- **TPI-Bench**: A comprehensive evaluation framework containing **TPI-Test** (2K) and **Janus-Test** (2K) for measuring interruption-handling strategy and speaker discrimination.

## Dataset

### Download from HuggingFace

```python
from datasets import load_dataset

# Load entire corpus
ds = load_dataset("pleasedpenguin/tpi-va-corpus")

# Training corpus (88K instances)
train_ds = load_dataset("pleasedpenguin/tpi-va-corpus", "TPI-Train", split="train")
hard_neg_ds = load_dataset("pleasedpenguin/tpi-va-corpus", "TPI-Train", split="hard_negative")

# Benchmarks
tpi_test = load_dataset("pleasedpenguin/tpi-va-corpus", "TPI-Test", split="test")
janus_test = load_dataset("pleasedpenguin/tpi-va-corpus", "Janus-Test", split="test")
```

Each sample contains:
| Field | Description |
|-------|-------------|
| `unique_id` | Unique sample identifier |
| `subset` | Dataset subset (`TPI-Train`, `TPI-Test`, or `Janus-Test`) |
| `taxonomy_top` | Top-level interruption category (7 types) |
| `taxonomy_sub` | Sub-category (26 types) |
| `taxonomy_timing` | `mid_speech` or `post_speech` |
| `user_utterance` | Primary speaker's utterance text |
| `interference_utterance` | Third-party's interruption text |
| `audio` | Combined audio (24kHz WAV) |

### Taxonomy

Our corpus covers **7 top-level categories** and **26 sub-categories** designed to capture diverse situations that can arise from third-party interruptions:

| Category | Sub-categories |
|----------|---------------|
| Agreement | Endorsement, Alignment, Justification |
| Assistance | Recall Assistance, Elaborative Addition, Strategic Reframing, Constraint Reminder, Modification |
| Clarification | Entity Specification, Detail Confirmation, Constraint Clarification, Goal Clarification |
| Disagreement | Simple Correction w/ Alternative, Veto w/ Justification, Procedural Objection, Request for Deferment |
| Floor Taking | Knowledge Display, Evaluative Commentary, Anecdotal Association |
| Tangentialization | Action Invalidation, Answer Preemption, Expedited Execution |
| Topic Change | Priority Alert, Task Coordination, Social Engagement, Spontaneous Inquiry |

## Framework Pipeline

Our pipeline enables users to build custom TPI-aware datasets and evaluate models. The pipeline consists of four stages.

All prompts are stored as editable text files in `prompts/` -- you can freely customize the classification criteria, response strategies, and evaluation rubrics to fit your own use case.

```
prompts/
├── classification.txt       # Define what makes an interruption Actionable vs Ignorable
├── answer_actionable.txt    # Response strategy when interruption is Actionable
├── answer_ignorable.txt     # Response strategy when interruption is Ignorable
├── janus_filter.txt         # Filter for semantically ambiguous samples (hard negatives)
├── eval_rsf.txt             # Evaluation: Response Strategy Following (RSF)
├── eval_oh_tpi.txt          # Evaluation: Overall Helpfulness for TPI-Test
└── eval_oh_janus.txt        # Evaluation: Overall Helpfulness for Janus-Test
```

All scripts support both **OpenAI API** and **local vLLM** servers:

```bash
# OpenAI API (set your key)
export OPENAI_API_KEY="your-api-key"
--model gpt-4o-mini

# Local vLLM server (we used Qwen3-235B-A22B-Instruct in our paper)
--model Qwen/Qwen3-235B-A22B-Instruct --api_base http://localhost:8000/v1
```

### 1. Actionable/Ignorable Labeling

Classify each interruption as **Actionable** (model should respond) or **Ignorable** (model should not respond).

```bash
# From HuggingFace
python scripts/labeling.py \
    --from_hf pleasedpenguin/tpi-va-corpus \
    --hf_config TPI-Train --hf_split train \
    --output labeled.jsonl \
    --model gpt-4o-mini

# From local JSONL
python scripts/labeling.py \
    --input examples/sample_data.jsonl \
    --output labeled.jsonl \
    --model gpt-4o-mini
```

### 2. Answer Strategy Generation

Generate VA responses based on the classification result using our reference response strategy.

```bash
python scripts/answer_strategy.py \
    --input labeled.jsonl \
    --output answered.jsonl \
    --model gpt-4o-mini
```

### 3. Hard Negative Generation via TTS

Construct speaker-aware hard negatives by re-synthesizing two-speaker utterances in a single speaker's voice, creating acoustically single-speaker audio that is semantically ambiguous.

```bash
python scripts/hard_negative_gen.py \
    --from_hf pleasedpenguin/tpi-va-corpus \
    --hf_config TPI-Train --hf_split train \
    --output hard_negatives/ \
    --reference_dir /path/to/reference_voices/
```

### 4. Evaluation Pipeline

Evaluate model responses on TPI-Bench using two LLM-based metrics:
- **Response Strategy Following (RSF)**: Whether the model follows the predefined strategy (0 or 1).
- **Overall Helpfulness (OH)**: Naturalness and usefulness of the response (1-5).

```bash
# Evaluate on TPI-Test (with HF benchmark data)
python scripts/eval_pipeline.py \
    --benchmark tpi_test \
    --from_hf pleasedpenguin/tpi-va-corpus \
    --predictions predictions.jsonl \
    --output results.json \
    --model gpt-4o-mini

# Evaluate on Janus-Test
python scripts/eval_pipeline.py \
    --benchmark janus_test \
    --from_hf pleasedpenguin/tpi-va-corpus \
    --predictions predictions.jsonl \
    --output results.json \
    --model gpt-4o-mini
```

## Installation

```bash
git clone https://github.com/pleasedpenguin/tpi-va.git
cd tpi-va
pip install -r requirements.txt
```

## Citation

```bibtex
@inproceedings{tpi-va-2026,
    title={Still Between Us? A Dataset and Framework for Third-Party Interruption in Voice Assistants},
    author={Dongwook Lee and Eunwoo Song and Che Hyun Lee and Heeseung Kim and Sungroh Yoon},
    booktitle={Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL)},
    year={2026}
}
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).
