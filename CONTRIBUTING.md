# Contributing

Thanks for helping. Please open an issue before starting a large change.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Before opening a pull request

```bash
ruff check . && ruff format --check . && mypy && pytest
```

- **Use synthetic data only.** Never put real family data in code, tests, issues, logs or
  screenshots, even with the names removed.
- Add a test for each behaviour change. Changes to history or features need a test showing that
  later events can't affect earlier rows.
- Modelling changes should report results against both baselines over several synthetic seeds, not
  just the best one.
- If you change `synthetic.py`, run `python scripts/generate_sample_data.py` and commit the result.
- Update the relevant page in `docs/`.

The design rules are listed in [CLAUDE.md](CLAUDE.md) and apply to people too.
