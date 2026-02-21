# semantic-diff

Semantic similarity scoring for JSON structures.

## Installation

```bash
pip install semantic-diff
```

### Optional backends

```bash
pip install semantic-diff[fastembed]
pip install semantic-diff[openai]
```

## Development

```bash
poetry install --with dev
poetry run pytest
poetry run mypy src/
poetry run ruff check src/ tests/
```
