# Security

## Reporting a problem

Please report vulnerabilities privately through **Security → Report a vulnerability** on the GitHub repository. Do not open a public issue for them. Include the affected version or commit, steps to reproduce and the impact you expect. If that button is missing, open an issue that only asks for a private contact and leaves out the details.

GradientTensor is alpha software maintained on a best-effort basis. Only the latest commit on `main` receives fixes.

## What the studio protects

- The server listens on 127.0.0.1 and requires a random token created at each start. The token is in the printed link, so treat that link as a password.
- Models load with `trust_remote_code=False` from safetensors files. Built-in models use fixed revisions.
- Uploaded datasets, reports and adapter archives have size limits. Adapter imports reject nested paths, unexpected files and changed hashes.
- Checkpoints resume only if every recorded file hash and the run settings match.
- Nothing is sent to Kaggle without confirmation. Kaggle notebooks are created as private.

## What it does not protect

- There is no sandbox. Built-in rewards only parse text; the studio does not run generated code or custom Python rewards.
- It is a single-user local tool. Do not expose the port to a network or share a running studio.
- Anyone who can write to the workspace folder (`GT_HOME`, `.lab` by default) can alter runs. Hashes detect accidental or partial changes, not an attacker who rewrites both files and manifests.
- Data in the workspace, including training examples, is not encrypted.
- Data sent to Kaggle is subject to Kaggle's terms and your account's security.
