# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

This repository is a freshly scaffolded CS4650 (Georgia Tech NLP) final course project. There are **no commits yet** and almost no code: the only source file is the `uv`-generated stub `multimodal-analysis/src/multimodal_analysis/__init__.py`. `data/`, `docs/pdf/`, `notebooks/`, and the top-level `src/` are empty placeholders.

Because so little is established, prefer asking about intended structure over inferring it, and update this file as the project takes shape.

## Layout

Two source roots coexist and their intended split is not yet defined — clarify before adding code to either:

- `multimodal-analysis/` — a self-contained `uv` package (its own `pyproject.toml`, `.python-version`, `src/` layout). This is the only part with a build configured.
- `src/` (repo root) — empty, unconfigured, not part of any package.

- `experiments/persona-neurons/` — self-contained experiment finding MLP neurons that steer Qwen3.5-0.8B's expressed persona. Protocol in its `SPEC.md`; shared settings in `config.yaml`.

Other placeholders: `data/` (datasets), `docs/pdf/` (reference papers / writeups), `notebooks/` (exploration).

## Commands

All tooling lives inside `multimodal-analysis/`, managed by [`uv`](https://docs.astral.sh/uv/). Run commands from that directory.

```bash
cd multimodal-analysis

uv sync                      # create/refresh .venv from pyproject.toml + uv.lock
uv run multimodal-analysis   # run the console-script entry point (multimodal_analysis:main)
uv add <pkg>                 # add a dependency (edits pyproject.toml and the lockfile)
uv run python -m <module>    # run anything inside the project venv
```

Requires Python >= 3.14 (`.python-version` pins 3.14); `uv` will fetch the interpreter if absent.

No test, lint, or format tooling is configured yet. If you add tests, `uv add --dev pytest` then `uv run pytest` (single test: `uv run pytest path/to/test_file.py::test_name`) matches the existing `uv`-centric setup.

## Notes

- `pyproject.toml` still carries placeholder metadata (`description = "Add your description here"`) and an empty `README.md` — worth filling in once the project's direction is settled.
- The build backend is `uv_build`, so the `src/<package_name>/` layout under `multimodal-analysis/` is required for the package to be discovered.
