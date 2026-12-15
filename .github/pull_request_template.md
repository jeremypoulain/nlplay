## What and why

<!-- What this pull request changes and the reason. Link the issue it closes, if any: "Closes #123". -->

## How it was tested

- [ ] CPU suite: `python -m pytest -m "not gpu and not native_build"`
- [ ] GPU and native-build tests (needed when a GPU code path or the SRU kernels change); GPU model:
- [ ] Training scripts rerun, reference-result comments updated (when defaults change)
- [ ] `ruff check nlplay tests scripts`

## Checklist

- [ ] A bug fix comes with a test that fails without it.
- [ ] User-visible changes are listed in `CHANGELOG.md` under the unreleased version.
- [ ] Still runs on CPU and on older GPUs (Pascal: no bfloat16, no TF32).
