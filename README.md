# GradientTensor

A local-first studio for post-training small language models: supervised fine-tuning, QLoRA and GRPO, with checkpoints, before-and-after evaluation and a model playground. Runs train on this computer or in a private Kaggle notebook. Alpha software.

## Install

With Python 3.12 (other versions are untested) and about 2 GB of disk space, more for models:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install "gradienttensor[rl] @ https://github.com/CommonCapital/GradientTensor/releases/download/v0.1.0/gradienttensor-0.1.0-py3-none-any.whl" -c https://raw.githubusercontent.com/CommonCapital/GradientTensor/v0.1.0/requirements/constraints.txt
gradienttensor serve
```

### From source

You need Python 3.12, Node 24 and about 2 GB of disk space, more for models. From a clone of this repository:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,rl]' -c requirements/constraints.txt
(cd apps/web && npm ci && npm run build)
gradienttensor serve
```

Open the printed link. Runs are kept in `.lab` in the folder where you start it. For a first check without downloads, choose **Models → Tiny GPT-2**, then **Training → This computer → Start local training**. Add `quant` to the extras for QLoRA on an NVIDIA GPU.

| Model | LoRA SFT | QLoRA SFT (CUDA) | GRPO |
|---|---|---|---|
| Qwen2.5-0.5B Instruct | Yes | Yes | Yes |
| Qwen3-0.6B | Yes | Yes | Yes |
| SmolLM2-135M | Yes | Yes | No |
| DistilGPT2 | Yes | No | Yes |
| Llama-style, Qwen2, Qwen3, Mistral, Nemotron and Gemma 3 models from Hugging Face or a folder | Yes | Yes | Yes |
| The same types with 2.5 to about 8 billion parameters, on a T4 | No | Yes | No |
| Public or local GPT-2 snapshots | Yes | No | No |

Tested on macOS (Apple Silicon, CPU) and Kaggle Linux (CPU, Tesla T4). Windows is untested.

## Use it from the command line or an AI agent

Everything except dataset editing also works without the browser, and every command prints JSON:

```bash
gradienttensor init sft-labels my-run
gradienttensor check my-run/job.json --fetch-tokenizer
gradienttensor train my-run/job.json --on local --download
gradienttensor wait RUN
gradienttensor report RUN
```

`gradienttensor guide` prints [the full guide](gradienttensor/guide.md): the job file, how to choose a method and reward, and how to read results. `gradienttensor COMMAND --help` lists the options.

- **Claude Code** finds the skill in `.claude/skills/gradienttensor` when it works in this repository. To use it elsewhere, copy that folder to `.claude/skills/` in your project. **Codex** and other agents read [AGENTS.md](AGENTS.md); in another project, tell them to run `gradienttensor guide`.
- **Checks come first.** `train` refuses jobs with examples that are too long or settings that do not fit, before any GPU time is used.
- **Results have a verdict.** `report` says `improved`, `worse` or `unclear`, using an exact sign test on the test examples whose result changed. `compare` ranks runs on validation data and leaves test scores out.
- **Uploads need your approval.** Kaggle commands stop unless `--accept-upload` is given, and the command line sends at most 10 Kaggle submissions in 24 hours. Set `GT_MAX_KAGGLE_RUNS` to change that. These guard against mistakes. They cannot stop an agent that ignores its instructions, so review what you let it run.
- Runs are kept in `GT_HOME`, or `.lab` in the current folder. Start the studio with the same one to see them there.

## Configure a run in the studio

If you only train on Kaggle, the studio itself needs just the lightweight server dependencies. From the repository root, install them in a virtual environment with
`python -m pip install fastapi uvicorn tokenizers 'pydantic>=2.9,<3'`. The studio uses `tokenizers` only to count tokens. Add `pyarrow` to import Parquet files.
Build the frontend with `(cd apps/web && npm ci && npm run build)` or unpack the Kaggle studio build into apps/web/dist. Run `python -m gradienttensor.cli serve` and open the printed localhost link. Training dependencies are only needed on the compute host. The homepage is at `/home.html`.

1. In **Models**, choose Qwen2.5-0.5B Instruct, Qwen3-0.6B, SmolLM2-135M, DistilGPT2 or the random tiny GPT-2 fixture. The built-in dataset contains 100 short synthetic sentiment classification examples. In **Datasets**, select the parity sample or upload a UTF-8 CSV with a header or a Parquet file, or JSONL with one object per line, e.g. `{"prompt":"Review: An excellent concert.\nSentiment:","completion":"positive"}`. Select prompt and completion columns, then click **Apply mapping**. Check the active dataset name and preview each split before continuing. The prior dataset remains active until mapping succeeds. See [Data formats](#data-formats) for conversations and limits. At least 10 distinct prompts are needed. Exact duplicates collapse and conflicting answers fail. The trainer inserts a newline before the completion and appends EOS; Qwen uses its chat format instead. The whole sequence must fit 512 tokens (128 for the tiny fixture).
2. In **Training**, set the objective, update method, rank, learning rate, steps and seed. LoRA alpha, dropout, adapted layers and examples per update are under **LoRA details**; see [Training settings](#training-settings). Choose **This computer** or **Kaggle** under Training destination. Both use the same job specification and split. No automatic fallback between destinations occurs.
3. Open **Results** to monitor runs and compare completed reports. Matching ignores surrounding whitespace. The sample datasets repeat one template, so scores measure performance on that template only.

### Reading the results

- **95% range** shows how much the test score could move by chance (Wilson interval). A perfect 4/4 is still compatible with a true rate near 51%.
- **Read this first** lists warnings: few test examples, answers that got worse, changes that may be chance, one answer given to every prompt, and validation loss that rose after an earlier low.
- **Scoring in batches**: held-out answers are written up to 16 at a time, grouped by prompt length, with half as many if memory runs out. On an Apple Silicon CPU, 48 DistilGPT2 answers took 5.9 instead of 42 seconds and were identical. On a Kaggle Tesla T4, the same Qwen2.5 GRPO job (50 steps, answers of up to 256 tokens, 80 held-out examples) took 879 instead of 2,512 seconds, with identical training, adapter weights, answers and peak memory. Rounding depends slightly on the batch, so an answer can occasionally differ from one written alone, for example in the playground. Scores before and after training use the same batches.
- **Cut-off answers**: with a limit of 16 tokens or more, reports count test answers that reached it without ending, before and after training, and warn when this may explain a score.
- **Validation during training** scores up to 50 validation examples (fewer, but at least 10, when answers are long) at the start, every 25 steps and at the end. These greedy checks use no random numbers, so they do not change training or exact resume. They add time, mostly for long runs.
- **Model card**: every export includes a README.md with the base model and its licence, settings, results with ranges, warnings and limits. It contains no training examples or generated text. You can also download it from Results, including for older reports. Add the data's source and licence, and one for your adapter, before sharing.

### Add a public model without downloading it here

In **Models → Hugging Face Hub**, search for a model, inspect it and choose **Add model**, or run `gradienttensor add-model OWNER/NAME`, which prints an ID to use as `model` in a job. This works for the same model types as a local import (below), up to 20 GB of weights, which covers 7–8 billion parameters in 16 bits. It needs the full installation.

- **What is downloaded here:** only the configuration, tokenizer and chat format, and the table of tensors at the start of each weight file. That is up to about 40 MB. All import checks, token counts and the memory estimate work from these.
- **Where the weights go:** straight to the machine that trains the model. On Kaggle they never pass through this computer. A local run downloads them only if you allow it.
- **Fixed version:** the ID contains the commit, so a later change by the publisher does not affect your runs. The training machine repeats the checks and refuses weights that differ.
- **Not supported:** models whose owner must approve downloads (such as Meta's Llama and Google's Gemma repositories), because the Kaggle notebook has no Hugging Face account, and repositories without tokenizer.json.
- **Large models** (above 2.5 billion parameters) need QLoRA on a Kaggle T4, so supervised fine-tuning only; the studio refuses LoRA runs whose weights alone would not fit. Their embeddings are kept in FP16, and the reload check runs after the trained model has left the GPU, comparing the scores after each validation prompt and all answers. Qwen2.5-7B-Instruct was trained this way on a Kaggle Tesla T4 (300 made-up conversations, 60 updates): 0 to 30 of 30 test answers in the right format, 353 seconds, 9,707 MiB peak, reload verified. This was more memory than first estimated, so estimates for large models now include a 30% margin: about 12 to 13 GB for 7–8B. Only short examples have been measured; longer ones need more.
- **Export:** adapters work as usual. Saving a merged 7B model computes in FP32 and needs about 32 GB of memory, so smaller computers refuse it.
- **Archive:** for bases above 2 GB, gradienttensor-run.zip leaves out the base, which stays in the notebook output under `lab`.

### Import a local model

In **Models → Import from this computer**, enter the full path of a model folder, or run `gradienttensor import-model DIRECTORY`, which prints the model ID as JSON. This needs the full installation, not only the lightweight studio. A folder inside the Hugging Face cache (`…/snapshots/<revision>`) works as it is.

- **Supported:** model types `llama` (for example Llama 3, TinyLlama and SmolLM2), `qwen2` (Qwen2 and Qwen2.5), `qwen3` (Qwen3 without mixture of experts), `mistral`, `nemotron_h` (see Nemotron below) and `gemma3_text` (Gemma 3 270M and 1B), plus GPT-2. Other types are refused, including Gemma 3 models that read images (4B and larger).
- **Files:** config.json, tokenizer.json and safetensors weights in one file, or in several files with their index, up to 20 GB together with 16-bit or 32-bit weights. Quantized weights and models with custom code are refused; Nemotron's custom code is ignored, because the project has its own version.
- **Chat format:** the import tests whether the model's own chat template can be used for training. If it can, prompts use it and conversations are supported. If not, prompts are sent as plain text; the Models page says which applies.
- **Mistral:** many Mistral chat formats refuse a system message or move it to the last question. Here it is always placed before the first question. H2O-Danube2 1.8B Chat was imported, trained with QLoRA and merged on a Kaggle Tesla T4: 0 to 30 of 30 test answers on made-up conversations, and all 10 checked answers of the merged model matched.
- **Nemotron:** NVIDIA uses this name for several designs.

  | Models | On a Kaggle T4 |
  |---|---|
  | OpenReasoning-Nemotron 1.5B, OpenMath-Nemotron 1.5B (Qwen2 design) | LoRA, QLoRA and GRPO |
  | OpenReasoning-Nemotron 7B, Llama-3.1-Nemotron-Nano 4B v1.1 and 8B v1, Nemotron-Orchestrator 8B (Qwen2, Llama and Qwen3 designs) | QLoRA |
  | Nemotron 3 Nano 4B, Nemotron Nano 9B v2 (hybrids of Mamba-2, attention and MLP layers) | QLoRA |
  | Nemotron 3 Nano 30B and larger, Nemotron-Mini 4B, quantized (FP8, NVFP4) versions | Not supported |

  The hybrids run on this project's own PyTorch version (`gradienttensor/nemotron.py`), so they need no custom code or compiled extensions. It is tested with small random models: scores match Transformers 5 one token at a time, and a whole text matches the same text read token by token. Nemotron 3 Nano 4B was then trained on a Kaggle Tesla T4 with the same data as the 7B run above: 0 to 30 of 30 test answers, 505 seconds, 7,775 MiB peak, reload verified. Nemotron Nano 9B v2 has not been run. Thinking is turned off, LoRA adapts attention and Mamba-2 layers by default, 4-bit layers compute in FP32, and fine-tuning recomputes activations to save memory. A merged model has the published weight names; loading an adapter elsewhere needs `from gradienttensor import nemotron` first. NVIDIA's model licences apply.
- **Older Llama and Mistral tokenizers:** those that add a space before text are supported; replies are encoded as they stand in the conversation, without that space.
- **Gemma 3:** `<end_of_turn>` ends each reply. 4-bit layers compute in FP32, because Gemma's values can exceed the FP16 range (103,000 measured in the 270M model, against a limit of 65,504); this is slower. Gemma 3 270M passed the same kind of test on a T4 with LoRA and QLoRA (0 to 30 of 30), and a GRPO run completed. Google's Gemma terms apply to the model and to adapters or merged models you share.
- **Checks:** tensor names and shapes must match config.json. The ID contains a hash of every file, and training stops if a file changed.
- **Disk:** the import makes one copy in `GT_HOME/models`. LoRA runs share it instead of copying it again where the file system allows. To remove an import, delete its folder there; finished runs keep working.
- **Memory:** weights are computed in FP32, and the reload check briefly needs two copies. A model with 1 billion parameters needs about 8 GB plus workspace. See the estimate in Training.
- **Kaggle:** the studio never uploads imported weights. To train there, save job.json, attach the model folder to the standalone notebook, and set `job_file` and `model_directory`.
- **Licence:** check the model's licence yourself. The exported card says it is not recorded.

### Data formats

| Format | Limit | Notes |
|---|---|---|
| CSV | 20 MB, 5,000 records | UTF-8 with a header row |
| JSONL | 20 MB, 5,000 records | One object per line |
| Parquet | 100 MB file | Needs `pyarrow`. The studio reads the first 5,000 records, or fewer if they exceed 20 MB of text, and says when it left some out. Columns with images or other binary data are ignored. |

**Conversations.** If a column holds lists of messages, the studio offers it as a conversation column. Both common layouts work: `{"role":"user","content":"…"}` and `{"from":"human","value":"…"}`. In CSV files the list must be JSON text.

- Each conversation is one example, so its turns never end up in different splits. Its last assistant reply is the answer to score, and everything before it is context.
- Supervised training learns from every assistant reply. Validation loss covers all of them, and exact match covers only the last. GRPO generates and rewards only the last reply.
- Messages must alternate between user and assistant and end with an assistant reply. One system message may come first. Tool calls, images and other roles are not supported.
- Conversations with earlier messages or a system message need a model with a chat format: Qwen2.5, Qwen3 or a suitable imported model. A conversation with just one question and one answer works with every model.
- The whole conversation must fit the 512-token limit. The data check shows how many do not; long conversations are not shortened automatically.

**Skip records that cannot be used** leaves out records with missing text, unsupported messages or a second, different answer to the same prompt, and lists the first reasons. Without it, the import stops at the first problem.

### Data checks

**Datasets** checks the active dataset before you train. The counts are also saved with each new run and appear as warnings in Results and in the model card.

- **Similar prompts** finds prompts that differ only slightly, using word overlap that ignores wording shared by most prompts. It reports held-out prompts that closely match a training prompt, and similar prompts with different answers. **Keep one of each** keeps the first of each group and creates a new split.
- **Token lengths** uses the selected model's own tokenizer. Tiny GPT-2 needs no file. Other models use a tokenizer already on this computer, or download only that file when you click the button. Training cannot start from the studio while an example is known to exceed the limit.
- **Long answers**: for supervised runs, scoring generates enough tokens for the longest validation or test answer plus one, with a minimum of 12 and a maximum of 64. GRPO runs use their rollout limit. The check counts scored answers longer than the limit, because they can never match exactly. Long answers make scoring slower. Reports made before this change always used 12 tokens, so their exact match is too low if answers were longer; Results points out differing limits when you compare runs.

Limits: paraphrases that use different words are not found. Prompts with different numbers or operators count as different questions, so "order 12" and "order 13" are not matched. Very repetitive large datasets may be searched only partly, and the studio says so. The checks do not compare your data with public benchmarks.

### Training settings

| Setting | Default | Range | Effect |
|---|---|---|---|
| LoRA alpha | Twice the rank | 1–256 | Scales the adapter by alpha ÷ rank. |
| LoRA dropout | 0 | 0–0.5 | Randomly drops adapter inputs during training to reduce overfitting. Scoring never uses it. |
| Layers to adapt | Query and value (GPT-2: its combined query, key and value layer) | One or more attention or MLP layers | More layers give the adapter more capacity and use more memory. |
| Examples per update | 1 | 1–16 | Averages gradients before each update. Each update takes proportionally longer; memory stays about the same. For GRPO this counts prompt groups. |

Steps always count updates, so 100 steps with 4 examples per update reads 400 examples. SFT cycles through the training examples without a break. GRPO finishes each pass over the prompts with a smaller update if they do not divide evenly.

Layer names are checked against the selected model before a job starts. A resumed run keeps the settings of its original. Checkpoints made before these settings existed resume as before, because unused settings are left out of the saved configuration and its hash.

**Precision:** `fast` keeps the frozen base model in FP16, while the adapter, optimizer and loss stay in FP32. It needs an NVIDIA GPU or Kaggle, works with LoRA only, and halves the memory of the base. `standard`, the default, trains exactly as before. Rounding differs between the two, so compare scores. Gemma 3 and hybrid Nemotron models are refused because their values can exceed the FP16 range. If a gradient does, the run stops with an error. On a Tesla T4 with Qwen3-0.6B, it sped up learning when examples were computed together, but not when they were computed one by one (26.8 instead of 21.3 seconds for 150 updates of one short example). In a GRPO run of 50 steps, learning took 45 instead of 170 seconds, partly because `standard` had to recompute values to fit in memory, but the whole run only fell from 985 to 904 seconds: most of the time goes into writing answers, which did not get faster. Test scores were similar in both comparisons.

**Batch short examples:** with 2 or more examples per update, fine-tuning can compute them together instead of one by one (`"batching": true` in a job file). Examples of similar length are grouped as long as they fit one context window (512 tokens) with padding, so the memory estimate does not change. Each example keeps the same weight, so the update is the same apart from rounding and the random choices of dropout (GPT-2 models have some built in). It changes nothing for examples longer than half the window. Off by default. One measured run on a Tesla T4 (Qwen3-0.6B, 300 made-up conversations of about 104 tokens, 60 updates of 8 examples, 30 of 30 test answers correct each time):

| Setting | Learning | Whole run | Peak memory while training |
|---|---|---|---|
| One by one | 70 s | 120 s | 2,771 MiB |
| Batched | 45 s | 94 s | 3,901 MiB |
| Batched, `fast` precision | 22 s | 79 s | 2,596 MiB |

Reports list the seconds spent on each stage: loading, scoring, writing GRPO answers, rewards, learning, saving and the final reload check.

### This computer

Install training dependencies in the server environment with `python -m pip install -e .` for LoRA. Use `python -m pip install -e '.[rl]'` for GRPO or `python -m pip install -e '.[quant]'` for QLoRA. Install a compatible CUDA-enabled PyTorch build for NVIDIA acceleration. Restart the server after installing packages. The studio checks PyTorch device availability in a separate process when you select This computer. It checks again before launching a job. Choose a compute option below.

| Compute | Behavior |
|---|---|
| Automatic | CUDA if available, otherwise CPU. Metal stays opt-in. |
| CPU only | Runs the worker on CPU even when a GPU is present. |
| NVIDIA CUDA | Requires a working CUDA device. Required for QLoRA. |
| Apple Metal | Experimental PyTorch MPS support for supervised LoRA. Unverified on Apple hardware. |

An explicit device selection fails if the device is unavailable. The worker records the device in run events and in report.json. For Metal the worker disables optional CPU fallback, saves the MPS random generator state with the checkpoint and samples tensor memory around training and reload. The reported highest sample can miss temporary allocations. It excludes other users of unified memory. See PyTorch's [MPS memory counter](https://docs.pytorch.org/docs/stable/generated/torch.mps.current_allocated_memory.html) and [generator state](https://docs.pytorch.org/docs/stable/generated/torch.mps.get_rng_state.html) for details. CUDA budget estimates are hidden for CPU and Metal.

Select **This computer**, choose compute and click **Start local training**. Offline mode is enabled initially. Choose Tiny GPT-2, an imported model or a cached model. For the first download of a pretrained model, uncheck Offline. Training data stays on the studio host. Runs write to GT_HOME/runs, including checkpoints, base and adapter. Local cancellation is cooperative. Keep the server running. Choosing This computer in a remotely hosted studio runs on its server host.

### Kaggle

Install the Kaggle CLI on the studio host with `pipx install kaggle` and run `kaggle auth login` in a terminal. Ensure the CLI is on the server PATH. Choose **Kaggle**, CPU or GPU, enter the signed-in username, review the dataset and authorize upload. **Start on Kaggle** creates a private Internet-enabled notebook using the account's quota. The studio sends code, the configuration and all examples, including held-out data. Only use data permitted on Kaggle. Credentials stay in the CLI environment.

**Results** polls remote status approximately every 20 seconds while open and imports results.json after verifying its configuration hash. Reopen Results after a restart to continue syncing. Use the notebook link for logs, remote cancellation and gradienttensor-run.zip. Large weights stay on Kaggle until downloaded. For manual transfer, **Download Kaggle notebook** saves the notebook without submitting it. Import it privately on Kaggle, enable Internet, choose CPU or GPU, run all cells and import results.json. Local model folders are excluded from automatic uploads.

The SFT trainer uses a fixed shuffled split (10% validation, 10% test rounded down, remainder train). It masks prompt tokens and uses one example per update unless gradients are accumulated, cycling in split order. It checks that adapter tensors changed, frozen weights stayed fixed, and validation logits and greedy generations survive reload. The test split is scored before and after training. Use fresh independent examples when tuning from these results.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and checks, [SECURITY.md](SECURITY.md) for the security model and [CHANGELOG.md](CHANGELOG.md) for changes.

A proposed command-line tool and Python library for scripted and remote training are described in [docs/sdk-cli-extension.md](docs/sdk-cli-extension.md). Not implemented yet.


Run `python3 scripts/package.py` after Python changes. For remote studio checks, review the files selected by scripts/studio_ci.py, then run `python3 scripts/studio_ci.py` and submit .lab/studio-ci privately using your own Kaggle account metadata. The generated check installs Node, runs Python API tests, builds the frontend and checks the browser workflow with Playwright. Select Kaggle to keep training off the studio host.

GPT-2 folders can be imported too. They need config.json, tokenizer.json, special_tokens_map.json containing eos_token, and one model.safetensors under 600 MB. See [Import a local model](#import-a-local-model).

## Scope

Experimental. The Python smoke test passed on Kaggle CPU. Fifteen backend tests, the production build and a Chromium workflow passed on Kaggle CPU. Browser coverage includes model selection, CSV mapping, split preview, notebook download, GPU report import and page width checks at 390 pixels. SQLite and run files default to .lab under the working directory. Set GT_HOME to change it. Polling provides local metrics. On POSIX, the studio detects a lost worker lock for running jobs. A shutdown during preparation or on Windows can leave an active record. New SFT checkpoints support manual continuation. No graph editor, sandboxed extensions, or production deployment support yet. Other environments remain unverified.

### Kaggle smoke test v1

[Private run](https://www.kaggle.com/code/nursan07/gradienttensor-sft-smoke/versions/1) · [Recorded report](docs/kaggle-v1.json)

All three Python tests passed on Kaggle x86_64 CPU with torch 2.11.0+cpu, transformers 4.57.6 and peft 0.18.1. Across 40 steps four LoRA tensors changed and frozen weights stayed fixed. Validation loss fell from 5.5173 to 5.0814. Exact match stayed at 0/10, with all ten post-training generations empty. Reload reproduced those outputs, so this is weak evidence of export equivalence. Use a pretrained fixture and compare logits before relying on model quality or export parity.

### Pretrained studio workflow

Import [GPU results](docs/results.json) or [CPU results](docs/cpu-results.json) in the studio. Both Kaggle runs used DistilGPT2 revision 2290a62682d06624634c1f46a6ad5be0f47f38aa with 150 LoRA updates, rank 8 and learning rate 0.0005. Both moved from 0/10 to 10/10 held-out exact matches, with frozen base weights and verified validation logits after export. The baseline generated review prose. The trained model produced the requested labels. Shared adjectives and sentence structure make this an output-format and training check, with limited evidence about unfamiliar reviews.

The Tesla T4 run reported 11.8 seconds inside the trainer and 706,313,216 peak allocated CUDA bytes. The x86 CPU run reported 36.3 seconds. These measurements exclude notebook setup and queue time.

## RL studio

Open **RL** and choose **Load counting preset** to replace the active dataset and settings with 40 counting prompts, DistilGPT2, rank 8, learning rate 0.0001 and 20 updates. Download the notebook from Training. The preset uses one generated token per completion and eight responses per prompt. It exercises policy updates on a synthetic task. A high reward for producing a number does not establish counting ability. If Qwen2.5 is selected, the preset keeps it and allows eight tokens, because Qwen writes one digit per token.

For custom data, map the prompt and reference in Datasets. In RL, choose a verifier, change the weights, and type a reference and candidate to preview their score. **Use GRPO with active dataset** keeps Qwen2.5 if it is selected, otherwise selects DistilGPT2, and keeps the current learning rate, rank, seed and step count. The preview is independent of dataset references. Uploading the downloaded notebook to Kaggle transfers all included data.

- Numeric v1 accepts one signed integer or decimal with up to 32 integer and 16 fractional digits. Decimal equality is exact. Expressions, units and exponents receive zero.
- JSON v1 requires a nonempty flat object with exactly the reference keys and scalar types. Correctness is the fraction of matching values. Duplicate keys, nonfinite numbers, nested structures and mismatched types receive zero. Increase the token limit for structured answers. Sparse rewards can cause every group to be flat.
- Exact label v1 is for classification. Correctness ignores capital letters, spacing and a final period. Format is met only when the answer is spelled exactly like one of the labels in the dataset, which needs 2 to 50 of them. The labels are saved with the run.
- Multiple choice v1 expects one letter as the reference, such as `B`, `B.` or `(B)`, with the options in the prompt. The letter may be followed by its option text, as in `B) Paris`. Format is met only when the answer is written like the reference. Answers with several letters receive zero.
- Final answer after reasoning v1 lets the model write its steps first. Correctness compares the final number with the reference. Format is met by exactly one line such as `Answer: 42` or `#### 42`, at the end. Without that line, the last number in the text counts. References can be plain numbers or worked solutions ending in such a line. Ask for the final line in your prompts: the RL tab can add that instruction to every prompt. Results, model cards and the playground report the final answer instead of exact match for these runs.
- **Load example data** in the RL tab loads made-up examples for these three templates: sentiment labels, multiple choice questions and word problems.
- Total reward is the weighted mean of correctness and format. A well-formed wrong answer receives only the format contribution. Preview and training share the same Python scorer. Executable reward code is disabled.

The RL extra pins TRL 0.24.0. The worker uses its GRPO loss with group scaling, constant learning rate, one iteration per group, clipping epsilon 0.2 and beta 0. One fresh prompt group is sampled per step, on one GPU even when more are present. If the estimate exceeds 90% of the GPU's memory, layers are computed a second time for their gradients instead of keeping every activation. This gives the same result with less memory, and takes a little longer per step. Group sizes range from 2 to 8 and completions from 1 to 256 tokens (at least 4 for JSON and 16 for reasoning). The prompt and completion must fit the 512-token limit together. GRPO continues directly from the prompt. SFT adds a newline. A run with no adapter change fails the update check. Results plots group rewards and counts flat groups. Except for final answers, held-out exact match compares stripped text and can differ from the reward's idea of correct. Evaluate both separately. GRPO checkpoints use TRL's directory format and can be resumed (see Continue a run). Each epoch's prompt order is seeded from the run seed plus the epoch number. The first epoch matches TRL's default order. Later epochs differ from TRL's default so that a resumed run can replay them exactly.

### GRPO verification

> **Two GPUs in earlier T4 runs.** Kaggle's T4 option has two GPUs. Until December 2026 the GRPO trainer used both, so the T4 GRPO runs in this README trained on two prompt groups (16 responses) per update instead of one. Their scores were measured correctly, but they are not directly comparable with the CPU runs. GRPO now uses one GPU. Checkpoints from the older runs continue on two. Supervised runs were not affected.

Open the [T4 report](docs/grpo-results.json) or [CPU report](docs/grpo-cpu-results.json) in Results. Both counting runs used 20 updates with groups of eight responses at temperature 1.25. The CPU run used one group per update, and 19 of 20 had nonzero reward spread. The GPU run used two groups per update (see the note below), and every update had nonzero spread. Both passed the adapter update, base freeze and reload checks. The four held-out answers were already correct before training and stayed correct. This fixture verifies the pipeline but cannot show an accuracy gain. JSON scoring was tested through the API and browser only.

## Qwen3-0.6B

Supports the same methods as Qwen2.5. The base is Qwen/Qwen3-0.6B at c1899de289a04d12100db370d81485cdf75e47ca (Apache-2.0, about 1.5 GB). Files, decoding defaults and precision are handled as described for Qwen2.5 below.

- **Thinking is always turned off.** Qwen3 normally writes its reasoning before the answer. Your example answers contain no such reasoning, and it would not fit the token limits. Training, scoring, GRPO, the playground and the studio's token counts therefore all use the template's `enable_thinking=False`, which puts an empty thinking block before the answer. Answers that contain `<think>` or `</think>` are refused.
- **Use the exported model the same way.** Other software turns thinking on by default. Pass `enable_thinking=False` there too, or the model sees a prompt it was not trained on. The model card says so.
- **Reasoning rewards** (`answer-v1`) work: the model then reasons inside its visible answer.
- **Conversations:** as in the published format, the empty block stands only before the last reply. Earlier replies are trained without it.

[Measured GRPO run](docs/qwen3-grpo-results.json) on a Kaggle Tesla T4: 400 made-up word problems with three or four steps, reward `answer-v1`, 50 updates, group 8, 256 tokens, learning rate 0.0001. Correct test answers went from 27 to 35 of 40 (8 improved, none got worse, p = 0.008), and validation from 32 to 37 of 40. In all 8 improved test cases the base model had skipped a step, and its answer never contained the right number. Answers in the requested format went from 4 to 40 of 40. It took 1,035 s and 6,175 MiB with recomputed activations; without them the same job ran out of memory. The test problems come from the same generator as the training problems, so this does not show better arithmetic in general. Qwen2.5-0.5B with the same data and settings went from 18 to 25 of 40, with many answers cut off at the token limit.

[Measured QLoRA run](docs/qwen3-qlora-results.json) on a T4: synthetic sentiment fixture, 40 updates, 51 s, 1,737 MiB peak, 0 to 10 of 10 test examples.

The prompt text was compared with the published template and tokenizer for single questions and conversations. Tests use a tiny random Qwen3 with the same traits for training, exact resume, GRPO, import, the playground and merged export.

## Qwen2.5-0.5B Instruct

Supports supervised LoRA, supervised QLoRA (CUDA) and GRPO with LoRA. The base is Qwen/Qwen2.5-0.5B-Instruct at 7ae557604adf67be50417f59c2c2f167def9a775 (Apache-2.0, about 1 GB).

- Each prompt is sent as one user message through Qwen's own chat template, which adds its default system message. Conversations are sent with their earlier messages, and a system message of their own replaces the default. The completion follows directly and ends with `<|im_end|>`. Training, evaluation, GRPO and the playground share this formatting, and the 512-token limit includes it.
- LoRA runs copy the published files unchanged into the run folder and compute in FP32. Fresh and resumed runs load from that copy. QLoRA runs store the quantized base.
- Qwen's published generation defaults (repetition penalty 1.1, top-k 20, temperature 0.7) are cleared, because they would otherwise apply silently to greedy evaluation and GRPO rollouts.
- Use a Kaggle GPU on computers with limited memory. FP32 weights take about 1.9 GB, and reload verification briefly needs a second copy.

Tests use a tiny random Qwen2 model with the same traits: BF16 weights, a chat template and sampling defaults. They check file preservation, chat formatting, identical training and playground outputs, and exact resume on CPU for SFT and GRPO.

[Measured LoRA run](docs/qwen-lora-results.json) on a Kaggle Tesla T4: synthetic sentiment fixture, 40 updates, rank 8, learning rate 0.0002, 39 s, 2058 MiB peak through training. Exact-match accuracy on 10 held-out prompts went from 0% to 100%, and the exported adapter reloaded correctly. The base model usually named the right sentiment already but in a full sentence, so this shows it learned the one-word answer format, not a new skill.

[Measured QLoRA run](docs/qwen-qlora-results.json) with the same data and settings on a Tesla T4: 57 s, 942 MiB peak through training (LoRA: 2058 MiB), 0% to 100% on the same 10 prompts, export reload verified.

Measured GRPO runs on the synthetic counting fixture (32 training prompts, 60 updates, group 8, 8 tokens, rank 8, learning rate 0.0001):

| Hardware | Mean reward, updates 1–10 | Mean reward, updates 51–60 | Held-out exact match | Seconds | Peak training MiB |
|---|---:|---:|---:|---:|---:|
| [Tesla T4](docs/qwen-grpo-results.json) | 0.04 | 1.00 | 0/4 → 4/4 | 92 | 5695 |
| [Kaggle CPU](docs/qwen-grpo-cpu-results.json) | 0.00 | 0.98 | 0/4 → 4/4 | 579 | — |

The base model tended to repeat the sequence; the trained model answers with only the next number. The held-out set has four prompts from the same template, so this shows that the GRPO loop learns, not general arithmetic ability. The planning estimate for this run is 12813 MiB, well above the measured peak, because it assumes full 512-token sequences.

## SmolLM2 and memory planning

Choose **Models → SmolLM2-135M**, then **Training → Supervised fine-tuning → Parameter update**. LoRA uses a frozen FP32 base. QLoRA requires CUDA and uses bitsandbytes NF4 with double quantization, FP16 computation and FP32 embeddings and norms. Both train query and value projections. The pinned base is HuggingFaceTB/SmolLM2-135M at 93efa2f097d58c2a74874c7e644dbc9b0cee75a2. The studio caps sequences at 512 tokens. GRPO is available for DistilGPT2 and Qwen2.5 with LoRA. Use the quant extra on standalone GPU workers. Generated notebooks install dependencies themselves.

The dashboard estimates peak allocation using the base weight sizes, a second copy for reload verification, 16 bytes per trainable parameter, a full-window activation and logits allowance and 256 MiB of headroom. This heuristic uses the current rank and rollout group size. The budget control only changes the warning. It cannot inspect the remote device. CUDA context and fragmentation can take additional memory. Results distinguishes the PyTorch peak through training, the peak through reload verification and the allocator's peak reserved memory. These are per-process measurements.

For SmolLM2 archives, use the project environment on the GPU worker and load the saved base from the extracted run directory. The QLoRA base is stored in quantized form.

```python
from pathlib import Path
import json
from peft import PeftModel
from gradienttensor.models import smollm

run = Path("extracted-run")
quantized = json.loads((run / "job.json").read_text())["method"] == "qlora"
base, tokenizer = smollm(run, quantized, reload=True)
model = PeftModel.from_pretrained(base, run / "adapter").eval()
```

### Measured SmolLM2 runs

Import [QLoRA](docs/qlora-results.json) and [LoRA](docs/smol-lora-results.json) separately in Results. Both Kaggle Tesla T4 runs used the synthetic sentiment fixture, 40 updates, rank 8, seed 42 and learning rate 0.0005. Both passed frozen-weight and export reload checks. Exact matches went from 0/10 to 10/10 on the same narrow test template.

| Method | Planned MiB | Peak through training MiB | Peak including reload MiB | Worker seconds |
|---|---:|---:|---:|---:|
| FP32 LoRA | 1886 | 564 | 1083 | 31.9 |
| NF4 QLoRA | 1188 | 257 | 367 | 57.7 |

The planning estimate assumes full 512-token sequences, while these examples were short. The measured peaks exclude non-PyTorch GPU allocations. Worker time includes loading and evaluation. These individual runs do not establish throughput or minimum hardware requirements for other datasets.

## Public model discovery

This section is about GPT-2; other types are described in [Add a public model](#add-a-public-model-without-downloading-it-here). In **Models**, search the Hugging Face Hub or paste an exact owner/model ID and click **Inspect exact repository**. The API queries only public metadata on demand. Review the linked files and licensing terms before using a result. Candidates need config.json, tokenizer.json and a single model.safetensors weighing at most 600 MB. A successful inspection records the exact repository and commit in the job. It does not guarantee compatibility with the trainer.

Choose **Use pinned revision**, select supervised fine-tuning and LoRA, then download the notebook. The Kaggle worker checks the same revision, downloads only the three listed files and verifies the GPT-2 configuration and tokenizer. The worker never enables remote model code. This path supports plain GPT-2 causal language models with at most 12 layers, width 768, 16 heads, 2,048 positions and 65,536 vocabulary entries. Some specialized checkpoints may still fail loading. Private, gated, sharded, pickle-only and custom-code models are excluded. For DistilGPT2 GRPO and SmolLM2 QLoRA use the built-in entries.

## Persistent comparisons

In **Results**, import each Kaggle results.json. The authenticated server stores the report, including generations and events, in the workspace SQLite database under GT_HOME. Files up to 5 MB are accepted by the studio. The same report can be imported again. Conflicting contents for the same run ID are rejected. The latest imported run opens after refresh. Pick an active report and a second run under **Compare with**. Times are import times in UTC. Weights and training archives remain separate.

The comparison flags missing or different split hashes. Even with matching splits, loss depends on the tokenizer and scoring setup. Compare exact match with the baseline, and check hardware and decoding settings before drawing conclusions. Reports are user-supplied data and are not signed.

The [Kaggle Hub smoke report](docs/hub-results.json) records a public DistilGPT2 snapshot, three LoRA updates and successful adapter reload. The Chromium check imported two results, refreshed the studio, compared the saved runs and exported a pinned Hub notebook.

## Continue or recover a run

Open **Results** and select a stopped local job or a completed direct Kaggle submission. Expand **Resume from checkpoint**, choose a saved step, and enter a target total through 1,000. For example, resuming step 25 with a target of 40 runs 15 additional updates. The new job keeps the parent ID, checkpoint step and data split. Its chart and elapsed time cover only the continuation. Evaluation still compares the frozen base with the final adapter.

New SFT and GRPO jobs publish a checkpoint every 25 steps, on the final update, and at the next safe boundary after a cancellation if work was done. The last two complete checkpoints are retained.

- SFT checkpoints (`<run>/checkpoint-N`) contain adapter weights, AdamW state, the step and random generator states. The step determines the next dataset row.
- GRPO checkpoints (`<run>/grpo/checkpoint-N`) are written by TRL: adapter weights, optimizer, scheduler, random generator states and trainer state. On resume, TRL restores all of them and skips the prompt groups already used.

GradientTensor seals each checkpoint with manifest.json after the trainer finishes writing it. The manifest holds every file hash and a signature of the training settings, base files, data split, device type and package versions (TRL included for GRPO). A directory without a manifest, for example after a crash during a save, is never offered. Before continuing, the worker verifies the manifest, rejects missing, extra or changed files, and compares the signature with the new run. The learning rate is constant. Older runs without manifests are ineligible. A changed environment or missing parent files can prevent recovery. Only use trusted workspace and Kaggle outputs. Integrity hashes are not signatures.

Local recovery runs offline using the parent's saved base. Each new run needs space for its own copy. For Kaggle, authorizing continuation retrieves the original job configuration, including examples, and submits a private child notebook with the parent output attached. The model and optimizer stay on Kaggle. Keep the original notebook output available.

If the training worker crashes on Kaggle, for example with an exception, an out-of-memory kill or a killed process, the notebook still finishes and publishes its output with failure.json instead of results.json. Kaggle only attaches outputs of notebook versions that finished, so this is what makes recovery possible. Results marks the run **failed** and shows **Find checkpoints to recover**. The studio downloads only the run's job.json and checkpoint manifests. It identifies the run by the job.json whose hash matches the submitted configuration and lists its sealed checkpoints. Choose one to continue as above. Full file hashes are verified inside the child notebook before training starts.

Recovery is not possible when the whole notebook ends in an error, for example a Kaggle time limit, a kernel crash or a cancellation. Kaggle publishes such outputs for download but does not attach them to new notebooks. A run that crashed before its first checkpoint also has to be started again.

### Recovery test evidence

The studio recovery flow was clicked through in a browser against a stand-in Kaggle command: finding checkpoints, the message when none exist, consent, and submission of a private continuation with the crashed run attached. The target defaults to the crashed run's original step count.

The CPU parity test trains Tiny GPT-2 LoRA for two updates, restores a child at step two and compares the combined loss sequence and every final adapter tensor with an uninterrupted four-update run. The [private Kaggle continuation report](docs/resume-results.json) records only steps 3 and 4 with export reload verified. The browser test exercises the local CPU worker inside a Kaggle environment. CUDA and QLoRA results are below. Exact parity on MPS and other training stacks remains unverified.

GRPO parity tests use Tiny GPT-2 with a dense deterministic test reward on the pinned stack (TRL 0.24.0, transformers 4.57.6, PEFT 0.18.1). A run stopped at step 3 and resumed to 6 matches an uninterrupted 6-step run in every reward and every adapter tensor. The same holds for a run stopped at step 12 and resumed to 15, after the 10-step epoch boundary. Before prompt order was seeded per epoch, that second case diverged at the first resumed step. Further tests reject unsealed, changed or extra checkpoint files and check that a cancellation seals a checkpoint at the next safe step. A mocked Kaggle test covers recovery from a failed notebook, decoy runs and manifests, and the continuation notebook.

On real hardware, a DistilGPT2 counting GRPO run (60 steps, Kaggle CPU) had its training worker killed with SIGKILL right after checkpoint 25 was sealed. The first attempt showed that Kaggle does not attach outputs of notebooks that end in an error, so the notebook now finishes and records failure.json. With that change, the run showed as failed, recovery found checkpoint 25, and a child notebook resumed it to step 60 with verified checkpoints and export. Its rewards and adapter did not match an uninterrupted control run, though.

The cause was the tokenizer rebuilt from a saved GPT-2 base. It dropped BOS and emitted token_type_ids, which GPT-2 adds to its embeddings, so TRL generated from shifted logits. Original DistilGPT2 runs were unaffected because they use the Hub tokenizer. SFT training, evaluation and the playground pass token IDs directly and were unaffected. After the fix, the same parent and control reproduced exactly on the pinned stack on Apple Silicon CPU: steps 26–30 matched in every reward and the final adapter file was byte-identical. The full 25 → 60 continuation was then repeated on Kaggle CPU from the same crashed run. All 35 rewards and the final adapter file hash equal the uninterrupted control's, including across the epoch boundary at step 32 ([resumed report](docs/grpo-resume-results.json), [control report](docs/grpo-control-results.json)).

On a Kaggle Tesla T4, two Qwen2.5 runs were resumed from their own checkpoints to the original end point and compared with the original runs. [QLoRA SFT, 25 → 40](docs/qwen-qlora-resume-results.json): all 15 losses, the predictions and the adapter file are identical. [GRPO LoRA, 50 → 60](docs/qwen-grpo-resume-results.json): rewards, predictions and the adapter file are identical. The GRPO segment is a weaker test because the model had already converged and every response group scored the same, so there was no new reward signal. A second GRPO test therefore used 100 synthetic multiplication prompts and resumed [25 → 50](docs/qwen-grpo-learning-resume-results.json) from the same [50-step control](docs/qwen-grpo-learning-control-results.json). Ten of the 25 resumed updates had nonzero gradients. All rewards, gradient norms, validation checks, predictions and the adapter file are identical. This shows exact resume, not better arithmetic: test exact match was already 10/10 before training. Bitwise results on other GPUs or package versions are not guaranteed.

## Model playground

Open **Playground** after local training completes, after a direct Kaggle run syncs in Results, or after importing an adapter ZIP. It has three views.

**Compare.** Select up to three adapters trained from the same base weights with the same method, objective and reward. Adapters that cannot share a session are greyed out with the reason. Enter up to 20 prompts, each with an optional reference answer. **Load held-out test set** fills the first 20 test-split prompts and references of the first selected run. For Kaggle runs this downloads splits.json from the run output and uploads nothing. Choose 1–128 new tokens and greedy decoding or sampling (temperature, top-p, seed).

Every column (the base model and each adapter) receives identical token IDs, context limit and decoding settings. With sampling, each prompt reseeds the generator to the same value before every model, so repeating a session reproduces it on the same hardware and software. SFT adds its training newline and GRPO continues directly. Prompts with a reference report stripped exact match, the same rule as training evaluation. GRPO runs also report the run's own reward scorer. The summary table shows exact matches, mean reward, mean generated tokens and mean generation seconds per model. Few prompts give noisy estimates. Timings exclude model loading and queue time, and the first prompt includes warm-up.

A session runs entirely in one place. Local runs and imported adapters run in an offline subprocess on this computer (CUDA if available, otherwise CPU). The base model loads once per session and adapters are switched in turn. Kaggle runs need consent and run in a new private notebook that attaches every selected run output, on CPU, or on GPU for QLoRA. Kaggle runs cannot share a session with local adapters because their base weights live in different places. Sessions are saved in the workspace database, survive page reloads, and can be reopened, saved as JSON or deleted under **Sessions**. A local session interrupted by a server stop is marked failed.

**Adapters.** This is the library of every adapter with verified weights: local runs, synced Kaggle runs and imported ZIPs. IDs never change; labels and notes are editable. Each entry shows the base, steps, rank, held-out exact match before and after training, base fingerprint, hardware and export history.

- **Download ZIP** verifies the adapter files against the hashes recorded at training time, then packages the adapter directory and manifest.json. The manifest includes the base fingerprint, model, method, objective, reward, settings, versions and file hashes. Base weights, optimizer state and examples are excluded. Each download is logged with its SHA-256.
- **Save merged model** adds the adapter to the original base weights and saves a complete Transformers model in `<workspace>/merged`. It works without PEFT or the original base. The command line equivalent is `gradienttensor merge RUN -o FOLDER`. Before the folder appears, the saved model is reloaded and its answers on up to 10 test prompts are compared with base plus adapter; differences are reported. Weights keep the precision of the base file, or use `--precision float32` for the closest copy. QLoRA adapters are merged into the full-precision base, not the 4-bit copy used in training, so their answers can differ from the run. If the base is not on this computer, you are asked before it is downloaded. The model card states that the weights are modified and whether the check passed. Conversion to GGUF is not included.
- **Verify files** re-hashes the adapter, and for local runs the base too. Kaggle entries are checked against a fresh download of the run output.
- **Import adapter ZIP** accepts GradientTensor exports up to 64 MB. Only `manifest.json` and flat `adapter/<file>` entries are allowed, and every file must match its manifest hash. Duplicates of adapters already in the library are detected. An imported adapter runs locally once a local run from the same base exists; the library says when none does. **Remove** deletes imported copies only. Training runs keep their adapters as provenance.

Integrity hashes detect accidental changes but do not authenticate who produced a ZIP. Only import archives you trust. Session JSON and Kaggle notebooks contain your prompts, so handle them as sensitive when using private inputs.

### Playground test evidence

Three automated tests cover the playground. The local test trains two Tiny GPT-2 LoRA runs from the same seeded base and compares both against the base on held-out and free prompts with seeded sampling. It checks that a repeated session reproduces every output. It then labels, verifies and exports an adapter, re-imports the ZIP once its run is gone, and runs the imported copy on the other run's identical base. Separate tests reject path traversal, extra files, changed weights and invalid manifests in imported archives, and check that a Kaggle session attaches every selected run output privately. In the studio, greedy held-out scores matched each run's training report (4/10 and 0/10).

A private Kaggle CPU session compared three earlier Tiny GPT-2 Kaggle runs, all attached to one notebook, on five held-out prompts with 8 new tokens. All four columns produced only newlines and scored 0/5, matching those runs' own 0/10 test results after 2–4 steps. This verifies the multi-output transport and hash checks, not model quality.

[Pretrained session report](docs/playground-results.json): two DistilGPT2 LoRA adapters trained on Kaggle CPU with the sentiment fixture (rank 8, learning rate 0.0005, 150 and 40 steps) were compared with their shared base in one private Kaggle CPU session. It used greedy decoding with 3 new tokens on 14 prompts: the 10 held-out test prompts plus 4 reviews with nouns and adjectives absent from training ("The museum was dull.", "The hotel was lovely.", "The lecture was boring and far too long.", "The trip was a delight."). The base continued with prose and matched 0/14. The 150-step adapter matched 14/14, including the four new reviews. The 40-step adapter matched 6/14 because it answered "negative" to every prompt. Its reported 40% held-out accuracy therefore reflects a collapsed single label, which the per-prompt comparison shows and the aggregate score does not. Fourteen prompts from one template are weak evidence of general sentiment ability.

The studio browser check passed twice on Kaggle CPU with the new playground steps. The first run logged one `database is locked` error on a history read while a training worker was writing. Schema setup now runs once per database per process instead of on every request, and the second run logged no lock errors. One clean run does not prove the race is gone. 

[QLoRA GPU session](docs/qwen-qlora-playground-results.json): on a Kaggle Tesla T4, the Qwen2.5 base was compared with the original QLoRA adapter and its resumed copy on 14 sentiment prompts, four of them with wording absent from training. The base matched 0/14 because it answered in sentences or refused; both adapters matched 14/14 with identical answers.

## License

GradientTensor is licensed under the [Apache License 2.0](LICENSE). Models and datasets keep their own licences; check them before sharing trained adapters.
