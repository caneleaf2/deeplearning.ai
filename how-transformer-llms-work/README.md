# How Transformer LLMs Work

Learning project exploring how transformer-based LLMs work.

## Setup

The project uses a virtual environment in `.venv` (Python 3.14).

```bash
# Activate the environment (Git Bash)
source .venv/Scripts/activate

# Install the package in editable mode with dev tools
python -m pip install -e ".[dev]"
```

## Project layout

```
how-transformer-llms-work/
├── pyproject.toml              # project metadata and dependencies
├── README.md
├── src/
│   └── how_transformer_llms_work/   # importable package
└── tests/                      # test suite
```

## Common commands

```bash
pytest          # run tests
ruff check .    # lint
ruff format .   # format
```
