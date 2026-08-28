# Contributing to PocketDiffuGEN

Thanks for considering a contribution. This project spans generative modeling, cheminformatics, and structural biology — contributions to any layer (model code, analysis wrappers, docs, tests) are welcome.

## Development setup

```bash
git clone <this repo>
cd PocketDiffuGen
pip install -e ".[dev]"
pre-commit install
```

## Before opening a PR

1. **Run the tests**: `pytest`. New behavior needs a new test; bug fixes need a regression test.
2. **Run linting**: `ruff check .` and `mypy pocketdiffugen` (pre-commit runs both automatically on commit).
3. **Keep PRs focused.** One logical change per PR — easier to review, easier to revert if needed.

## Ground rules for this codebase specifically

- **Never fabricate results.** If a code path needs a trained model, an API key, or an external binary that isn't available, it must raise a clear, actionable error (see `PredictorNotConfiguredError`, `RetrosynthesisBackendUnavailable`, `FileNotFoundError` with install instructions throughout `pocketdiffugen/`) — never silently return a placeholder number. This is a hard rule, not a style preference: this is a scientific tool, and a made-up ADMET score or docking result is actively harmful.
- **New external integrations** (a new docking engine, a new ADMET API, a new retrosynthesis backend) should follow the existing pattern: a real call to the real service/binary, with a documented, testable failure mode when it's unavailable.
- **Equivariance matters.** Changes to `pocketdiffugen/models/egnn.py` or `equivariant_diffusion.py` should keep (or extend) `tests/test_egnn.py`'s rotation/translation equivariance check — a broken equivariance property is a silent correctness bug, not a crash.
- **Prefer real, small tests over mocks.** Most of this codebase (RDKit computations, the diffusion model's forward pass, the retrosynthesis heuristic) is fast enough to test for real with tiny inputs; reach for a mock only when the real thing needs network access or paid credits.

## Reporting issues

Please include: what you ran, what you expected, what happened instead, and your environment (`python --version`, `pip show pocketdiffugen`, whether you're on CPU/GPU).
