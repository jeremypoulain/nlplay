# Security policy

## Supported versions

Security fixes go into the latest release published on PyPI. Older releases do not receive fixes.

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub:
[Report a vulnerability](https://github.com/jeremypoulain/nlplay/security/advisories/new)
(the *Security* tab of the repository, then *Report a vulnerability*). Do not open a public issue.

Include the affected version, a description of the issue and, if possible, steps or code to reproduce it.
You should receive an answer within a week. Once a fix is released, the advisory is published with credit
to the reporter unless you prefer to stay anonymous.

## Scope

In scope: the `nlplay-ml` package (imported as `nlplay`), its SRU / SRU++ C++ and CUDA sources, the dataset and word-vector download
code, and the release workflows of this repository.

Out of scope: vulnerabilities in dependencies (report them upstream; nlplay's CI audits its dependencies
with pip-audit), and the example scripts in `scripts/` when run on untrusted data or checkpoints.
Loading a checkpoint or pickle from an untrusted source is unsafe in PyTorch and scikit-learn in general.
