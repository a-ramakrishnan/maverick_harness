# Maverick Harness — Project Conventions

- Package root: `src/maverick_harness/` (Python 3.12+, managed with `uv`).
- Always run `uv run ruff check src` after editing Python files.
- Keep `src/maverick_harness/` domain-agnostic; benchmark adapters live in `benchmarks/`.
- Never commit `.env`, `traces/`, or `jobs/`.
