# Contributing

## Development setup

Use Python 3.10 or newer.

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Before opening a pull request

Run the checks relevant to your changes:

```bash
ruff check src/sagan src/sagan_trade tests
ruff format --check src/sagan src/sagan_trade tests
pytest tests -v
mkdocs build --strict
python -m build
python -m twine check dist/*
```

Keep package code under `src/`, automated tests under `tests/`, documentation under `docs/`, and non-package research experiments under `research/`.

Do not commit generated binaries, local datasets, credentials, API tokens, session cookies, or machine-specific paths. Add reproducible fixtures and sanitized configuration examples when they are needed by tests.

## Pull request expectations

- Explain the problem and the intended change.
- Include tests for new behaviour and regression fixes.
- Keep changes focused; avoid mixing package changes with unrelated research experiments.
- Update documentation when public APIs or supported workflows change.
- Never include live credentials or personally provisioned account data.
