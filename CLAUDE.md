# Project guidance

The main CS4650 project is the modality-gap study, restricted to
Qwen3-VL-Embedding-2B and EmbeddingGemma 2. Read README.md.

- Source: src/modality_gap/; use relative imports and the root uv project.
- Commands: uv sync; uv run modality-gap --help; uv run modality-gap report.
- Cached numerical analyses do not require loading models or calling APIs.
- Data/checkpoints: root data/ and results/. Large binaries and images stay ignored.
- Reports: reports/RESULTS.txt. Preserve raw scientific checkpoints and provenance.
- Earlier side experiments and excluded models are only in git history (commit 99bab97).
  Do not reintroduce them into the active package.
- Notebooks: notebooks/experiments.ipynb runs the pipeline by calling src stages;
  notebooks/figures.ipynb only plots results/**/*.json into paper/figures and paper/tables.
  Put computation in src/ (called from experiments.ipynb), plotting in figures.ipynb.
- Paper: paper/main.tex (ACL); it \input's the generated tables and figures.
- The experiment queue is paused by user request. Do not restart inference without
  an explicit request. - Regression checks: uv run python -m unittest discover -s tests -v.
- Architecture is confounded with training, model size, and input interface.
  Projected movement along a gap is not Euclidean gap closure or proof of mediation.

Do not create Markdown files unless the user explicitly requests them.
Use existing numerical outputs or plain-text reports for routine results.
