# Changelog

## 0.1.0

First release, still alpha. Interfaces and file formats can still change.

### Added

- Studio for datasets, supervised fine-tuning, GRPO, results and Kaggle runs.
- Homepage at `/home.html`: scroll through a recorded training run, pick a goal and copy its commands, try the reward rule, and replay the measured speed test. The studio's logo links to it.
- Results open with every test answer as a dot (kept, newly right, lost, wrong) and say whether the change is proven, using the same sign test as `gradienttensor report`.
- The studio's key is shared by all tabs of a browser, so the printed link is needed once per start. After a restart, a page explains where to find the new link, and open tabs continue once it is opened.
- Studio design: a loss surface you can rotate, with a full-screen view that compares SGD, Momentum and Adam and saves pictures or a looping video; the next run's model, data and settings shown on every setup page; quick search (Cmd/Ctrl+K); page links that work with Back and Forward. Motion can be paused and follows the system's reduced-motion setting.
- Qwen2.5-0.5B Instruct, SmolLM2-135M, DistilGPT2 and pinned public GPT-2 models.
- Playground that compares up to three adapters with their base, plus an adapter library with export, verification and import.
- Checkpoint resume for SFT and GRPO, and recovery of crashed Kaggle runs.
- Model card in every adapter export, uncertainty ranges, result warnings and validation checks during training.
- Dataset checks for near-duplicates, held-out examples that match training prompts, token lengths and answers too long to score.
- Import of Llama-style and Qwen2 models from a folder, in the studio or with `gradienttensor import-model`, for LoRA, QLoRA, GRPO and the playground.
- Parquet import, and conversations with several turns for Qwen2.5 in training, scoring, data checks and the playground.
- Option to skip records that cannot be used when importing, with the reasons listed.
- Settings for LoRA alpha, dropout, adapted layers and gradient accumulation. Jobs that do not use them are unchanged, so existing checkpoints still resume.
- Reward templates for exact labels, multiple choice and a final answer after reasoning, with example data. GRPO answers may have up to 256 tokens (was 32).
- GRPO reports show held-out correctness and format before and after, and warn when mostly the format improved.
- Command line with JSON output for the whole workflow: check, train, wait, report, compare, ask, resume and export, here or on Kaggle.
- Guide for AI agents (`gradienttensor guide`, AGENTS.md and a Claude skill). Kaggle uploads from the command line need `--accept-upload`.
- Reports count test answers cut off at the token limit and warn when that may explain a score.
- Qwen3-0.6B, and import of Qwen3 models, with thinking turned off in training, scoring, GRPO and the playground.
- Time per stage in reports, and an optional 16-bit mode (`precision: fast`) for LoRA on NVIDIA GPUs.
- Optional batching of short examples within one fine-tuning update (`batching: true`).
- Public Hugging Face models of up to 20 GB, checked from their small files and downloaded only where they are trained (`add-model`), and QLoRA for models of about 7–8 billion parameters.
- Import of weights split into several files.
- NVIDIA Nemotron models, including the hybrids Nemotron 3 Nano 4B and Nemotron Nano 9B v2, without custom code or compiled extensions.
- Import of Mistral-type models and text-only Gemma 3 models (270M and 1B).
- Export of a complete model with the adapter merged in, from the adapter library or with `gradienttensor merge`, checked against the adapter before it is saved.
- Installable package that includes the studio and the Kaggle notebook, so neither a clone of the repository nor Node is needed.
- Memory estimates for large models follow full runs of Qwen2.5-7B and Nemotron 3 Nano 4B on a T4, with a 30% margin.
- Apache-2.0 licence, pinned dependency versions and automated tests.

### Changed

- Held-out answers are written in batches of up to 16 instead of one at a time, so scoring is several times faster. An answer can occasionally differ from earlier versions through rounding.
- The warning that a score change may be chance now uses an exact sign test on the examples whose result changed, not overlapping ranges.
- Prompts and answers may have up to 4,096 characters each (was 1,024), and CSV or JSONL files up to 20 MB (was 6 MB). The model's token limit still applies.

### Fixed

- GRPO that would nearly fill the GPU now recomputes activations instead of running out of memory, as Qwen3-0.6B with eight 256-token answers did on a T4.
- GRPO on a machine with two GPUs, such as Kaggle's T4 option, trained on two prompt groups per update instead of one. It now uses one GPU. Older two-GPU checkpoints continue as they started.
- The studio and Kaggle exports work from any folder, not only the repository root.
- GRPO on models with a context below 512 tokens now checks the prompt and answer against the model's own limit.
- Supervised runs scored answers longer than 12 tokens as wrong even when correct. The limit now follows the reference answers, up to 64 tokens.
- Resumed GRPO runs on GPT-2 models used a tokenizer that shifted the model's outputs.
- GRPO prompt order after a resume differed from an uninterrupted run beyond the first epoch.
- GRPO ignored the CPU-only setting on machines with an NVIDIA GPU.
- Kaggle session limits and rate limits were reported as login problems.
