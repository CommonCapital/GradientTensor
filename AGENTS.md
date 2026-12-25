# GradientTensor for AI agents

## Use it to train a model

Run `gradienttensor guide` (or read [gradienttensor/guide.md](gradienttensor/guide.md)). In short: `check`, `train`, `wait`, `report`. Every command prints JSON. Ask the user before `--accept-upload`.

If the command is not installed, use `.venv/bin/python -m gradienttensor.commands` or follow Install in [README.md](README.md).

## Change its code

- Read [CONTRIBUTING.md](CONTRIBUTING.md) for setup and the checks to run before a pull request.
- Run `python3 scripts/package.py` after any change to Python files, tests included, and commit the notebook.
- List new test files in `.github/workflows/tests.yml`.
- `tests/test_settings.py` holds hashes of existing jobs. Never update them: saved checkpoints depend on them. New `Spec` and `Reward` fields must stay out of the serialized form while unused.
- Do not change how data is split (`split_indices`). It would make old and new scores incomparable.
- The server and the command line must not import torch. Model work runs in a separate process.
- `.lab` holds the user's runs. Do not edit or delete it, and use another `GT_HOME` for experiments.
- Keep `gradienttensor/guide.md` in step with the commands. `tests/test_commands.py` checks the ones it names.
