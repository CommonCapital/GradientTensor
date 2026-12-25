# GradientTensor SDK and CLI extension

**Status:** proposed, not implemented. This document describes a future extension and is not a description of current behaviour.
**Relates to:** Technical specification v0.1, §2 (shared JobSpec), §5 (trainer adapter contract), §8 (plugin SDK), §10 (JobSpec and API), §13 (repository and packaging), §14 (roadmap).

> **Status, December 2026:** the command line is built, with AI agents as its first users. See `gradienttensor guide`. It differs from this plan in four ways: the command is `gradienttensor` only, because `gt` belongs to another common tool; job files are JSON and use the studio's own setting names, with `data` naming the examples; output is always JSON; and `report` includes a verdict. The packaging split, Python library and reward plugins are still future work, as are an MCP server and budgeted sweeps.

## 1. Summary

GradientTensor ships today as a local studio: a FastAPI server and a React UI. This extension makes the same capabilities available without the browser through:

1. **A command-line tool (`gt`)** to validate, run, monitor, evaluate, compare and export post-training jobs, locally or on Kaggle.
2. **A Python library (`import gradienttensor as gt`)** with a small, versioned public API for the same operations, plus a reward plugin interface.

The studio, the CLI and the library are three front ends to one core. They read and write the same workspace, submit the same immutable job file, and produce the same reports and artifacts. A run started from the CLI appears in the studio, and the reverse.

## 2. Positioning: what this is and is not

GradientTensor does **not** aim to be another RL optimization library. TRL, Unsloth, verl and OpenRLHF already implement the training algorithms, and GradientTensor delegates to them (GRPO already runs through TRL). Re-implementing losses and optimizers would duplicate mature work and contradict spec §5 ("use backend-native loss implementations").

The extension exposes the layer **around** the trainer, which those libraries do not provide as one package:

| Capability | Where it lives today |
|---|---|
| Versioned, hashed job definition with pinned model revisions | `core.Spec`, `hub.py` |
| Bounded, non-executable verifiers and weighted rewards | `rewards.py` |
| Training checks: adapter changed, base frozen, export reload parity | `train.py` |
| Baseline vs trained evaluation on a frozen split | `train.py`, `history.py` |
| Exact checkpoint resume with fingerprint checks | `checkpoints.py` |
| Multi-adapter comparison against the shared base | `playground.py`, `play_service.py` |
| Adapter export with provenance manifest, verification and import | `play_service.py` |
| Local or Kaggle execution behind one interface | `execution.py` |

The one-line pitch: *a reproducible post-training workflow that verifies its own results, running on your machine or a free remote GPU, from a browser, a terminal or a script.*

## 3. Why it is worth doing

- **The spec already requires it.** "No-code by default, low-code for composition, Python SDK for advanced researchers." "Make the CLI and UI submit the same immutable JobSpec."
- **Where the users are.** Researchers and engineers work in scripts, notebooks, CI and remote shells. A browser-only tool excludes them.
- **Remote execution from weak hardware.** `gt train job.yaml --on kaggle` lets a laptop without a usable GPU run real jobs and get verified reports back. Few tools offer this, and it is the main differentiator for individual learners.
- **Reproducibility.** A job file under version control, re-run from a terminal or CI, is stronger evidence than settings clicked in a UI.
- **Testability.** A scriptable surface makes end-to-end tests, examples and documentation simpler than browser automation.

## 4. Goals and non-goals

### Goals

- A single, versioned job file format (`job.yaml`, schema v1) shared by the studio, the CLI and the library.
- A CLI covering the full first-time workflow from spec §15: import → data → template → train → evaluate → compare → export.
- A small Python API with explicit stability guarantees.
- A reward plugin interface for user-written Python verifiers.
- Packaging that installs the CLI and studio without PyTorch, with training stacks as extras.
- Identical results and reports regardless of front end.

### Non-goals

- New training algorithms or custom loss implementations.
- A distributed training framework.
- A hosted service. Everything stays local-first; Kaggle stays an explicit, opt-in transport.
- Running untrusted, model-generated code outside a sandbox. Spec §12 still applies.

## 5. Architecture

```
            Studio (React)        gt CLI          Python scripts / notebooks
                  │                  │                        │
                  ▼                  ▼                        ▼
            FastAPI routes      cli commands         gradienttensor public API
                  └──────────────────┼────────────────────────┘
                                     ▼
                        Core services (no torch import)
            job schema · validation · capability matrix · registry
            workspace store · execution transports · reports · artifacts
                                     │
                    ┌────────────────┴─────────────────┐
                    ▼                                  ▼
             Local worker process              Kaggle private notebook
         (train / evaluate / compare)       (same worker code, packaged)
                    │
            Trainer adapters → TRL / PEFT / Transformers
```

Rules carried over from the spec:

- The API process, the CLI process and library calls that only submit or inspect jobs **never import torch or load weights**. Model work happens in the worker subprocess or the Kaggle notebook (spec §2).
- Every front end submits the same canonical job file. Its hash is the job's configuration identity (`config_hash` in reports today).
- One workspace (`GT_HOME`, default to be decided, see §12) holds runs, the registry database, imported adapters and sessions for all front ends.

## 6. Job file format (schema v1)

The current `Spec` embeds every dataset row inline, accepts only a fixed set of model IDs, and has no schema version. A public format must be stable, readable and diff-friendly. Proposed `job.yaml`, aligned with spec §10:

```yaml
schema_version: 1
name: counting-grpo
model:
  id: distilgpt2                      # built-in alias, registered snapshot hash, or hf:<repo>@<sha>
dataset:
  path: data/counting.jsonl           # or id: <registered dataset id>
  sha256: 3f1c…                       # recorded on first validate; mismatch fails the run
  fields: {prompt: prompt, completion: answer}
  split: {seed: 42, validation: 0.1, test: 0.1}
training:
  objective: grpo                     # sft | grpo   (dpo later)
  update: lora                        # lora | qlora (full later)
  steps: 20
  learning_rate: 0.0001
  seed: 42
  lora: {rank: 8}
reward:                               # required for grpo
  template: math-v1
  weights: {correctness: 1.0, format: 0.2}
  group_size: 8
  max_completion_tokens: 1
  temperature: 1.25
evaluation:
  baseline: true
checkpoint:
  interval_steps: 25
  keep_last: 2
```

Rules:

- **Canonical form.** Before hashing and submitting, the loader resolves aliases and defaults, inlines the dataset hash, and serializes to canonical JSON. That canonical document is what `job.json` stores and what the studio already submits.
- **Validation is shared.** The YAML loader converts to the same Pydantic models the API uses. Error messages name the YAML path (`training.update`) and the reason, as the UI does today.
- **Versioning.** `schema_version` increments only on breaking changes. Older versions are migrated on load or rejected with a clear message.
- **Data stays out of the job file.** The job references data by path or ID plus hash. When a job is sent to Kaggle, the transport bundles the referenced data explicitly, after consent (see §9).
- **Mapping from today's `Spec`:** `method` → `training.update`, `objective` → `training.objective`, `lr` → `training.learning_rate`, `rank` → `training.lora.rank`, `alpha` → `training.lora.alpha`, `dropout` → `training.lora.dropout`, `targets` → `training.lora.target_modules`, `accumulation` → `training.gradient_accumulation`, `rows` → `dataset`, `reward.group` → `reward.group_size`, `reward.tokens` → `reward.max_completion_tokens`.

## 7. CLI design

Entry point `gt` (keep `gradienttensor` as an alias). Every command that changes state prints the run or session ID. Every command accepts `--json` for machine-readable output and returns a non-zero exit code on failure.

| Command | Purpose | Notes |
|---|---|---|
| `gt init <template> [dir]` | Write a starter `job.yaml` and sample data | Templates: `sft-sentiment`, `grpo-counting`, `grpo-json` |
| `gt validate job.yaml` | Schema, capability matrix, token lengths, memory estimate | No model loading. Prints a resolved summary and the config hash |
| `gt train job.yaml --on local\|kaggle` | Submit a run | `--device auto\|cpu\|cuda\|mps`, `--offline`; Kaggle needs `--accept-upload` or an interactive prompt |
| `gt runs` | List runs in the workspace | Local and synced Kaggle runs |
| `gt status <run>` / `gt logs <run> [--follow]` | Progress, metrics, state | Follows local events or polls Kaggle |
| `gt cancel <run>` | Graceful stop at the next safe step | Local cooperative cancel; Kaggle prints the notebook link |
| `gt resume <run> --step N --total M` | Continue from a verified checkpoint | Same checks as the studio |
| `gt report <run> [--compare <run>]` | Baseline vs trained metrics, split-hash check | Mirrors the Results view |
| `gt compare <run>… --prompts file.jsonl` | Playground session from the terminal | Same rules: ≤3 adapters, same base, one location |
| `gt adapters [list\|verify\|label\|import\|remove]` | Adapter library | Same hash checks as the studio |
| `gt export <run> -o adapter.zip` | Adapter ZIP with manifest | Logged in export history |
| `gt models [import\|search\|inspect]` | Model registry and Hub pinning | Wraps `models.register` and `hub.resolve` |
| `gt serve [--port]` | Start the studio on the same workspace | Existing behaviour |
| `gt doctor` | Environment check | Python, packages, PyTorch device probe, Kaggle CLI login status (never reads credential contents) |

Example session on a laptop without a GPU:

```bash
pip install gradienttensor            # no torch
gt init grpo-counting my-run && cd my-run
gt validate job.yaml
gt train job.yaml --on kaggle --accelerator cpu --accept-upload
gt logs 4f2933af --follow
gt report 4f2933af
gt compare 4f2933af --prompts held-out --tokens 8
gt export 4f2933af -o counting-adapter.zip
```

## 8. Python library design

### Public API (stable within a minor version)

Only names exported from `gradienttensor/__init__.py` are public. Everything else is internal and can change without notice.

```python
import gradienttensor as gt

job = gt.Job.from_yaml("job.yaml")          # or gt.Job(model=..., dataset=..., training=...)
job.validate()                               # raises gt.ValidationError with field paths
plan = job.estimate()                        # memory estimate, token stats, split counts

run = gt.train(job, on="kaggle", accept_upload=True)   # returns gt.Run immediately
run.status(); run.events(); run.wait(timeout=3600)
report = run.report()                        # typed object, same fields as report.json

session = gt.compare([run], prompts=["7 is even?"], tokens=8, decoding=gt.Greedy())
session.wait().summary

gt.export(run, "adapter.zip")
gt.adapters.verify(run.id)
```

| Object | Responsibility |
|---|---|
| `gt.Job` | Load, build, validate and hash job files |
| `gt.Run` | Handle for a submitted run: status, events, wait, cancel, resume, report |
| `gt.Report` | Typed report: baseline/trained metrics, checks, hardware, versions |
| `gt.Session` | Playground comparison handle |
| `gt.Workspace` | Select or open a workspace other than the default |
| `gt.reward`, `gt.RewardResult` | Reward plugin registration (see below) |

### Reward plugins

A user-written Python reward runs in the **user's own worker process**, on their own machine or notebook. That is the same trust level as any script they run. Shape, following spec §8:

```python
@gt.reward("support-ticket-v1", version="1.0.0", deterministic=True, timeout_s=2)
def score(task: dict, completion: str) -> gt.RewardResult:
    ...
    return gt.RewardResult(total=0.8, components={"format": 1.0, "correct": 0.6})
```

Requirements:

- Results must be finite floats in [0, 1]. Invalid results fail the step loudly rather than being silently clipped.
- The plugin's name, version and source hash are recorded in the report, so a run documents the exact reward it used.
- A plugin is referenced from `job.yaml` as `reward.plugin: mypackage.module:score`. The studio displays such jobs but cannot edit the reward.
- **Sandbox boundary:** plugins that execute model-generated code (code tests, SQL) must use the sandbox client, which spec §12 requires before executable templates are enabled. Without an isolation backend, those templates stay disabled. Plugins themselves are not sandboxed.
- Kaggle: plugin source is bundled into the notebook only with explicit consent, like data.

### Trainer adapter contract

The library is also where spec §5's contract becomes a real extension point (`prepare`, `train`, `evaluate`, `checkpoint`). It stays internal until at least two backends implement it. Publishing an interface with one implementation would freeze the wrong abstraction.

## 9. Execution, consent and security

- **Transports:** `local` (worker subprocess) and `kaggle` (private notebook), as today. Future transports (SSH worker, remote GPU) plug into the same interface and need the authentication, encrypted transport and signed manifests from spec §12.
- **Consent is explicit in every front end.** Uploading data, prompts or plugin code to Kaggle requires `accept_upload=True` in the library, `--accept-upload` or an interactive confirmation in the CLI, or the checkbox in the studio. Non-interactive runs without the flag fail with an explanation.
- **Credentials** stay in the Kaggle CLI's own store or environment, never in job files, reports or logs. `gt doctor` reports whether a login exists without reading it.
- **Remote model code** stays disabled (`trust_remote_code=False`) and weights load from safetensors only.
- **Imported artifacts** keep the current checks: flat archive entries only, per-file hashes, size caps. Hashes detect corruption; they do not authenticate the publisher. Signed manifests are a later addition.

## 10. Packaging and distribution

Current state: `torch` is a required dependency in `pyproject.toml`, so installing the studio installs the full training stack. Proposed layout:

| Install | Contents |
|---|---|
| `pip install gradienttensor` | CLI, studio server, job schema, validation, Kaggle transport, reports, adapter library |
| `gradienttensor[train]` | torch, transformers, peft, accelerate, safetensors (pinned compatible ranges) |
| `gradienttensor[rl]` | `[train]` + trl (pinned) |
| `gradienttensor[quant]` | `[train]` + bitsandbytes (pinned) |
| `gradienttensor[dev]` | pytest, httpx, playwright, build tooling |

- The built web UI (`apps/web/dist`) ships inside the wheel as package data, so `gt serve` needs no Node.js.
- Publish to PyPI as `0.x` and label it experimental until the v0.1 release test (spec §14) passes.
- Kaggle notebooks install the same released wheel (or the packaged sources for development builds) instead of embedding source files.
- Provide a dependency lock that has been tested end to end.
- Check the PyPI name `gradienttensor` and the `gt` command for conflicts before the first release. Fall back to `gtensor` if needed.

## 11. Versioning and compatibility

- **Semantic versioning.** While on 0.x, minor versions may break the public API, with a changelog entry and a migration note. From 1.0, breaking changes require a major version.
- **Separate version numbers** for the package, `schema_version` (job files), the report format and the adapter manifest format. Each is recorded in run outputs.
- **Old artifacts stay readable.** New versions must open older reports and import older adapter ZIPs, or reject them with an explicit reason.
- **Deprecation:** a public name is kept for at least one minor release with a warning before removal.

## 12. Implementation plan

Each phase ends with tests, an example and updated docs, following the spec's critical-path rule: something runnable first, layers after.

| Phase | Scope | Acceptance evidence |
|---|---|---|
| **A. Job format** | `job.yaml` schema v1, loader, canonical JSON, migration from today's `Spec`, dataset by reference with hash | Round-trip tests; studio and YAML produce identical config hashes for the same job |
| **B. CLI core** | `init`, `validate`, `train --on local\|kaggle`, `runs`, `status`, `logs`, `cancel`, `report`, `export`, `doctor` | Kaggle run started from the terminal on a low-end laptop and visible in the studio; CPU smoke test in CI |
| **C. Packaging split** | Torch-free core, extras, bundled UI, wheel build | Fresh virtualenv: `pip install gradienttensor && gt serve` works without torch |
| **D. CLI parity** | `resume`, `compare`, `adapters`, `models` | Every studio workflow reachable from the terminal |
| **E. Python API** | `gt.Job`, `gt.train`, `gt.Run`, `gt.Report`, `gt.compare`, `gt.export` | Notebook example for the spec §15 first-time workflow; API surface test that fails on unintended exports |
| **F. Reward plugins** | `@gt.reward`, plugin references in job files, provenance in reports, Kaggle bundling with consent | Plugin test suite with adversarial examples (spec §7) |
| **G. Release** | PyPI 0.x, install guide, changelog, compatibility matrix | Someone unfamiliar with the code completes the workflow from the docs alone |

Ordering constraints:

- Phase A comes first: every other phase depends on a stable job format.
- Phases B and C can run in parallel after A.
- Phase E waits until the job format has survived several real runs with pretrained models (not only the Tiny GPT-2 fixture).
- Phase G waits for general model support (at least one modern small chat model for SFT and GRPO). Otherwise the first public release would only train GPT-2-class models.

## 13. Risks and costs

| Risk | Mitigation |
|---|---|
| Public API freezes design too early | Stay on 0.x; keep the exported surface small; trainer adapters stay internal until two backends exist |
| Support load doubles (docs, issues, examples) | One example per workflow; `gt doctor` output requested in issue templates |
| CLI and studio drift apart | Both call the same core services; CI test submits the same job through both and compares config hashes and reports |
| Users treat GradientTensor as a trainer replacement | State the positioning in docs (§2); link backend projects |
| Kaggle quota or API changes break the remote path | Transport isolated behind one interface; clear errors; manual notebook download stays available |
| Plugin code running with user privileges | Documented trust model; executable-code templates require the sandbox |

## 14. Open questions

1. Default workspace location: keep `.lab` in the working directory (current) or move to `~/.gradienttensor` (spec §11)? Per-project workspaces suit the CLI, a global one suits the studio. A likely answer: global by default, `--workspace` or `GT_HOME` per project.
2. Should `gt train --on local` wait in the foreground by default (simple for scripts) or detach (like the studio)? Proposal: foreground with `--detach`.
3. Should job files allow inline rows for tiny examples, or always require a data file?
4. Is YAML required, or is JSON-only acceptable for v1? YAML is friendlier to write by hand; JSON avoids a dependency.
5. Where should plugin registration live for Kaggle runs: bundled source, or a pip-installable package reference?
6. Licence for the published package (spec §15 proposes MIT or Apache-2.0).

## 15. Definition of done

The extension is complete when a user can install GradientTensor from PyPI without PyTorch, write or generate a job file, train on Kaggle from a terminal, inspect the verified report, compare adapters and export one, all without opening the browser. The same run must also be fully usable in the studio, and a Python script must be able to do the same steps through the public API.
