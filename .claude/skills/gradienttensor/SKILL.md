---
name: gradienttensor
description: Fine-tune (SFT, LoRA, QLoRA) or reinforce (GRPO) small language models with the gradienttensor command, locally or on a private Kaggle GPU, and judge whether the result really improved. Use when the user wants to train, fine-tune, evaluate, compare or export a small LLM or adapter, or to design a GRPO reward.
---

Run `gradienttensor guide` and follow it. It matches the installed version.

If the command is missing, look for a clone of the GradientTensor repository and use its virtual environment (`.venv/bin/gradienttensor`). Otherwise show the user the install steps from its README and ask before installing: the packages need about 2 GB.

Always:

1. Run `check` before `train`, and fix every problem it lists.
2. Ask the user before adding `--accept-upload`. It sends their examples to Kaggle.
3. Report the verdict, the test counts and every warning. `unclear` is not an improvement.
