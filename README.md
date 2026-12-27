# GradientTensor

**Fine-tune a small language model. Then prove it got better.**

GradientTensor trains open models on your examples, on your own computer or a private Kaggle GPU, and tests them before and after on examples they never saw. Use it in the browser, from the command line, or let Claude or Codex run it. Free, Apache-2.0, alpha.

![The Results page: every test answer as a dot, 27 correct before and 35 after](apps/web/shots/results.webp)

## Why it is different

Most training tools end with a loss curve and an adapter file. GradientTensor ends with an answer: **improved, worse or unclear**.

1. **A verdict, not a feeling.** Every run scores the same unseen test examples before and after. An exact sign test then decides whether the change is real. 27 → 35 of 40 counts as improved (p = 0.008); 3 → 5 of 10 does not.
2. **The file you export is the model you tested.** Each run reloads the saved adapter and compares its scores and answers with the trained model. A difference fails the run.
3. **Resume is exact.** A run continued from a checkpoint ended with the *byte-identical* adapter of an uninterrupted one, for fine-tuning and reinforcement learning, on a T4.
4. **Problems show up before they cost anything.** A job with examples that are too long, or a model that cannot fit, is refused before any GPU time is used. Near-duplicates between training and test data give a warning.
5. **Made for agents and people alike.** The browser, the command line and AI agents share the same runs. Commands print JSON with the reason and the fix, and nothing is uploaded without a yes.

**When to use something else:** [Unsloth](https://github.com/unslothai/unsloth) for speed, [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory) and [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) for more models, methods and several GPUs, [Hugging Face Skills](https://github.com/huggingface/skills) for agents that train on Hugging Face's cloud. Some of them also have a browser studio or agent support. None of their introductions, read on 27 December 2026, describes a statistical verdict on whether the model improved.

## Measured results

One run each on a Kaggle Tesla T4 (16 GB), unless noted. Test answers are exact matches on held-out examples. Times include loading and testing, but not Kaggle's queue. Every number links to its full report, which you can open in the studio.

| Model | Method | Test answers, before → after | Time | Peak memory |
|---|---|---:|---:|---:|
| Qwen2.5-7B Instruct | QLoRA | [0 → 30 of 30](docs/qwen2.5-7b-qlora-results.json) | 353 s | 9,707 MiB |
| Nemotron 3 Nano 4B | QLoRA | [0 → 30 of 30](docs/nemotron3-4b-qlora-results.json) | 505 s | 7,775 MiB |
| H2O-Danube2 1.8B (Mistral type) | QLoRA | [0 → 30 of 30](docs/danube2-qlora-results.json) | 106 s | 3,776 MiB |
| **Qwen3-0.6B, word problems** | **GRPO** | [**27 → 35 of 40**](docs/qwen3-grpo-results.json) | 1,035 s | 6,175 MiB |
| Qwen3-0.6B, batched, 16-bit | LoRA | [0 → 30 of 30](docs/speed-batched-fast-results.json) | 79 s | 2,663 MiB |
| Qwen3-0.6B | QLoRA | [0 → 10 of 10](docs/qwen3-qlora-results.json) | 51 s | 1,737 MiB |
| Qwen2.5-0.5B Instruct | LoRA | [0 → 10 of 10](docs/qwen-lora-results.json) | 39 s | 3,935 MiB |
| Qwen2.5-0.5B Instruct | QLoRA | [0 → 10 of 10](docs/qwen-qlora-results.json) | 57 s | 1,557 MiB |
| Qwen2.5-0.5B Instruct, counting | GRPO | [0 → 4 of 4](docs/qwen-grpo-results.json) | 92 s | 5,695 MiB |
| Gemma 3 270M | LoRA | [0 → 30 of 30](docs/gemma3-lora-results.json) | 45 s | 2,627 MiB |
| Gemma 3 270M | QLoRA | [0 → 30 of 30](docs/gemma3-qlora-results.json) | 60 s | 1,961 MiB |
| SmolLM2-135M | LoRA | [0 → 10 of 10](docs/smol-lora-results.json) | 32 s | 1,083 MiB |
| SmolLM2-135M | QLoRA | [0 → 10 of 10](docs/qlora-results.json) | 58 s | 367 MiB |
| DistilGPT2 | LoRA | [0 → 10 of 10](docs/results.json) | 12 s | 674 MiB |
| DistilGPT2, no GPU (Kaggle CPU) | LoRA | [0 → 10 of 10](docs/cpu-results.json) | 36 s | |

**How to read this.** The runs from 0 to all correct teach a fixed answer format from 100 to 300 made-up examples. They prove that training, testing and export work for that model, not that it became smarter. The word problems are harder: 8 answers improved and none got worse, but they come from the same generator as the training examples. The counting test has only 4 examples, too few for a verdict, and that run used both GPUs of Kaggle's T4 option; GRPO now uses one.

**Speed.** The same Qwen3-0.6B job, 30 of 30 correct each time:

| Setting | Learning | Whole run |
|---|---:|---:|
| [Standard](docs/speed-single-results.json) | 70 s | 120 s |
| [Short examples batched](docs/speed-batched-results.json) | 45 s | 94 s |
| [Batched, 16-bit base](docs/speed-batched-fast-results.json) | **22 s** | **79 s** |

**Exact resume**, compared with uninterrupted runs:

| Run | Continued from | Result |
|---|---|---|
| Qwen2.5 QLoRA, T4 | [step 25 of 40](docs/qwen-qlora-resume-results.json) | 15 of 15 losses and the adapter file identical |
| Qwen2.5 GRPO, T4 | [step 25 of 50](docs/qwen-grpo-learning-resume-results.json) | All rewards, gradients and the adapter file identical |
| DistilGPT2 GRPO, CPU, after its process was killed | [step 25 of 60](docs/grpo-resume-results.json) | 35 of 35 rewards and the adapter file identical |

**Tests.** 238 automated tests cover training, exact resume, GRPO, rewards, imports, export, the playground and the command line. They need no downloads and [run on GitHub](https://github.com/CommonCapital/GradientTensor/actions) with every push.

## Models and methods

| Models | LoRA | QLoRA | GRPO |
|---|:-:|:-:|:-:|
| **Built in:** Qwen2.5-0.5B, Qwen3-0.6B | ✓ | ✓ | ✓ |
| **Built in:** SmolLM2-135M | ✓ | ✓ | |
| **Built in:** DistilGPT2 | ✓ | | ✓ |
| **From Hugging Face or a folder:** Llama type, Qwen2, Qwen2.5, Qwen3, Mistral, Gemma 3 (text only), Nemotron | ✓ | ✓ | ✓ |
| The same, 2.5 to about 8 billion parameters, on a T4 | | ✓ | |
| Nemotron hybrids: 3 Nano 4B, Nano 9B v2 (9B not run yet) | | ✓ | |
| Other GPT-2 models | ✓ | | |

- **LoRA** trains a small adapter. **QLoRA** does it on a 4-bit model and needs an NVIDIA GPU or Kaggle. **GRPO** is reinforcement learning: the model writes several answers and learns from the better ones.
- **Five reward templates:** numbers, JSON, exact labels, multiple choice, and a final answer after reasoning.
- **Data:** CSV, JSONL, Parquet and conversations, 10 to 5,000 examples of up to 512 tokens each.
- **Afterwards:** compare up to three adapters with the original model, then export the adapter or a complete merged model.
- **Not included:** full fine-tuning, images, several GPUs, custom reward code, GGUF export, and models that need approval to download.

## Install

You need Python 3.12 and about 2 GB of disk space, more for models. Tested on Macs with Apple silicon (training on the CPU) and Linux; Windows is untested.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install "gradienttensor[rl] @ https://github.com/CommonCapital/GradientTensor/releases/download/v0.1.0/gradienttensor-0.1.0-py3-none-any.whl" -c https://raw.githubusercontent.com/CommonCapital/GradientTensor/v0.1.0/requirements/constraints.txt
```

To train on Kaggle, also run `pipx install kaggle` and `kaggle auth login`. To install from source, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Use it

### In the browser

```bash
gradienttensor serve
```

Open the printed link. For a first run without downloads: **Models → Tiny GPT-2**, then **Training → This computer → Start local training**. The result opens in **Results**.

### From the command line

```bash
gradienttensor init sft-labels my-run                        # an example job and data to edit
gradienttensor check my-run/job.json --fetch-tokenizer       # finds problems before training
gradienttensor train my-run/job.json --on local --download   # prints the run's ID
gradienttensor wait RUN
gradienttensor report RUN                                    # scores and the verdict
gradienttensor merge RUN -o my-model                         # a complete model folder
```

`--download` fetches the model, about 1 GB here. For a Kaggle GPU, use `--on kaggle --owner YOUR_KAGGLE_NAME --accept-upload` instead of `--on local --download`. It sends your examples to a private notebook in your account.

### With Claude or Codex

Paste this into your agent:

> Read AGENTS.md in https://github.com/CommonCapital/GradientTensor and install it. Then fine-tune a small model on my data. Check the job first, ask me before any upload, and tell me honestly whether the test score improved.

Agents learn the rest from `gradienttensor guide`. To make Claude Code use it by itself in a project, add the skill there:

```bash
curl --create-dirs -o .claude/skills/gradienttensor/SKILL.md https://raw.githubusercontent.com/CommonCapital/GradientTensor/v0.1.0/.claude/skills/gradienttensor/SKILL.md
```

## More

[Reference](docs/reference.md): every option, limit and measurement · [Guide for agents](gradienttensor/guide.md) · [Changelog](CHANGELOG.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md)

Licensed under [Apache-2.0](LICENSE). Models and datasets keep their own licences.
