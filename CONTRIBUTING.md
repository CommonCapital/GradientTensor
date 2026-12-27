# Contributing

## Set up

Python 3.12 and Node 24 are the versions used by the automated tests.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,rl]' -c requirements/constraints.txt
(cd apps/web && npm ci && npm run build)
```

## Before opening a pull request

```bash
python -m pytest -q tests
(cd apps/web && npm run build)
python3 scripts/package.py
```

- Tests use tiny random models on CPU and need no downloads or accounts.
- `scripts/package.py` rebuilds `kaggle/GradientTensor.ipynb`, which embeds the Python source. Commit the result; the automated tests check that it is current.
- Add new test files to `.github/workflows/tests.yml`.
- Add a test for each bug fix. Changes to training or resume need one that compares against an uninterrupted run.
- Report measured results with the hardware, settings and sample size, and say what was not tested.
- Never commit credentials, private data, model weights or the `.lab` workspace.

## Making a release

Set the version in `pyproject.toml` and the heading in `CHANGELOG.md`, commit, then run `python scripts/release.py`. It builds the studio and writes a wheel to `dist/` that contains it and the Kaggle notebook. A wheel built any other way lacks both.

Contributions are accepted under the [Apache License 2.0](LICENSE), as described in section 5 of the licence.
