# GradientTensor guide for AI agents

Fine-tune (SFT, QLoRA) or reinforce (GRPO) language models of up to about 1 billion parameters (up to 8 billion with QLoRA), on this computer or a private Kaggle GPU. Every command prints one JSON object. On failure it is `{"error": {"code", "message", "fix"}}` and the exit code is 1.

## Workflow

```
gradienttensor doctor                              # packages, devices, workspace, limits
gradienttensor init sft-labels my-run              # or write job.json yourself
gradienttensor check my-run/job.json --fetch-tokenizer
gradienttensor train my-run/job.json --on local    # returns a run ID at once
gradienttensor wait RUN                            # up to 100 s, then done: false; repeat it
gradienttensor report RUN --examples 5
gradienttensor export RUN -o adapter.zip           # small, needs the base model
gradienttensor merge RUN -o my-model               # complete model folder, as large as the base
```

A run ID can be shortened to its first characters. Runs belong to the workspace: `GT_HOME`, or `.lab` in the current folder. Keep using the same one. `gradienttensor serve` shows the same runs to a person in a browser.

## Ask the user first

- **Kaggle uploads their examples and uses their quota.** Without `--accept-upload` the command stops and says what it would upload. Add the flag only after the user agreed to that upload. At most 10 submissions per 24 hours; do not raise `GT_MAX_KAGGLE_RUNS` yourself.
- `--download` (base model, up to 1.5 GB) and `--fetch-tokenizer` (2-11 MB) fetch public files from Hugging Face. They send no data.

## Job file

```json
{
  "model": "qwen2.5-0.5b", "objective": "sft", "method": "lora",
  "steps": 200, "lr": 0.0002, "rank": 8, "seed": 42,
  "data": {"path": "data.jsonl", "prompt": "question", "completion": "answer"}
}
```

- `data.path` is relative to the job file: CSV, JSONL or Parquet, 10 to 5,000 unique prompts. For conversations use `"messages": "column"` instead of prompt and completion. `"skip": true` leaves out unusable records.
- One step trains on one example (SFT) or one prompt group (GRPO). `check` reports `passes` over the data; 1 to 3 is a usual start for SFT.
- Optional: `alpha`, `dropout`, `targets`, `accumulation`. Change any setting for one command with `--set lr=0.0005`.
- `"precision": "fast"` keeps the frozen base in 16 bits. NVIDIA GPUs and Kaggle only, LoRA only, not Gemma 3 or hybrid Nemotron. It needs less memory; compare its scores with a `standard` run, because rounding differs. On a T4 it speeds up learning mainly together with `batching`, not for single short examples.
- `"batching": true` with `accumulation` of 2 or more computes short examples of one update together (SFT only). The update is the same apart from rounding and dropout, and memory stays within one 512-token example. For 100-token examples on a T4, learning took 45 instead of 70 seconds, and 22 with `fast` as well.
- `report` shows `stage_seconds`: setup, scoring, writing (GRPO answers), rewards, learning, saving, checking.
- Data is split 80/10/10 with a fixed rule. Give 300 or more examples, so the test set has at least 30.
- Prompt and answer together must fit 512 tokens.

## Choose a model and method

| Goal | Use |
|---|---|
| Try the pipeline in seconds, no download | `model: demo` (random weights, learns nothing useful) |
| Real tasks and conversations | `qwen2.5-0.5b`, or `qwen3-0.6b` (a little larger, better at word problems in our test; thinking is always turned off) |
| Example answers exist | `objective: sft` |
| Answers can be scored but not shown, or SFT has stalled | `objective: grpo`, LoRA only |
| Little GPU memory | `method: qlora`, needs an NVIDIA GPU or Kaggle |

`gradienttensor add-model OWNER/NAME` adds a public Llama-style, Qwen, Mistral, Nemotron or text-only Gemma 3 model and prints its ID. It downloads only small files (up to about 40 MB); the weights go straight to the machine that trains the model. Above 2.5 billion parameters, use `method: qlora` on Kaggle. Nemotron 3 Nano 4B and Nemotron Nano 9B v2 are hybrids: QLoRA fine-tuning only on a T4. For GRPO with a Nemotron, use a small Qwen-based one, such as `nvidia/OpenReasoning-Nemotron-1.5B`. Models whose owner must approve downloads are refused. `gradienttensor models` lists all models here, including imported folders. Start from SFT when you can: it is faster and more reliable than GRPO.

## GRPO rewards

`"reward": {"template": "answer-v1", "tokens": 192, "group": 4, "temperature": 1.0, "correctness": 1.0, "format": 0.2}`

| Template | Reference | Tokens |
|---|---|---|
| `math-v1` | one number | 1-8 |
| `json-v1` | flat JSON object | 4+ |
| `label-v1` | short label, 2-50 different ones | 4-16 |
| `choice-v1` | one letter | 2-4 |
| `answer-v1` | number, or worked steps ending in `Answer: 42` | 128-256 |

- Before training, test the reward: `gradienttensor score job.json --candidate "good" --candidate "bad"`.
- GRPO learns only when answers in a group score differently. Look at `rollouts.no_signal` in `status` and `report`. If nearly all updates have no signal, cancel and change the task, reward or temperature.
- `reward_scores` in the report shows held-out correctness and format before and after. If mostly format rose, the model learned the format, not the task. Say so.
- `cut_off` in the report counts test answers that hit `tokens` before they ended, before and after training. If it falls while the score rises, part of the gain may be shorter answers, not better reasoning. If it stays high, raise `tokens`.
- Ask the base model first (`score` some of its answers, or a run with few steps). If it is already right on most prompts, use harder ones: there is nothing left to learn.

## Read results honestly

- `verdict.result` is `improved`, `worse` or `unclear`, from an exact sign test on test examples whose result changed. Report `unclear` as no proven change, whatever the percentages look like.
- Pass on every entry in `warnings`.
- Choose settings with `gradienttensor compare RUN RUN`, which ranks on validation data. Look at the test score once, for the final choice. Picking by test score makes it meaningless.
- `ask RUN --held-out` shows real answers next to the base model's. Read some before you claim success: the base may be right in another format.

## Export a complete model

`merge` adds the adapter to the original base weights and saves an ordinary Transformers folder. It then reloads that folder and compares its answers with base plus adapter.

- `checks.same_as_adapter` should equal `checks.prompts`. If not, repeat with `--precision float32` (about twice the size for most models).
- On `needs_download`, ask the user, then add `--download`.
- After QLoRA, answers can differ from the run, because training used a 4-bit base. Pass on that warning.

## When something fails

| Code or status | Do |
|---|---|
| `not_ready` | Fix each entry in `problems` |
| `busy` | One local run at a time: `wait` or `cancel` |
| local run `failed` | Read `error` and `log`, then `resume RUN --total STEPS` if `checkpoints` is not empty |
| Kaggle run `failed` | `recover RUN`, then `resume RUN --total STEPS --accept-upload` |
| Kaggle refuses or rate limits | Wait 15 minutes. Do not retry in a loop: the first submission may exist |

Kaggle runs queue for up to 20 minutes. Small ones then take 5 to 15 minutes; GRPO with long answers takes longer: 50 steps of 8 answers with up to 256 tokens, plus scoring 80 held-out examples, took 15 minutes on a T4. Start one, do other work, and call `wait RUN --timeout 3600` in the background.
