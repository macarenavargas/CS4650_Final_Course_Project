# Modality-gap project

CS4650 project studying how task instructions change embedding geometry and
text-to-image retrieval. Models: **Qwen3-VL-Embedding-2B** and **EmbeddingGemma 2**.
Datasets: COCO and Flickr30k, each with 400 images and 2,000 captions.

```text
src/modality_gap/  Main package and CLI
data/            Local datasets and curated manifests
results/         Saved numerical results and embedding checkpoints
notebooks/       experiments.ipynb (runs src stages) and figures.ipynb (plots saved JSON)
paper/           ACL-format paper (latexmk main.tex)
docs/pdf/        Model technical reports
tests/           Regression checks
```

Run from the repository root:

```sh
uv sync
uv run modality-gap --help
uv run modality-gap analyze --dataset coco
uv run modality-gap analyze-sweep --dataset coco
uv run modality-gap analyze-followup --dataset coco
uv run modality-gap analyze-paper --dataset coco
uv run modality-gap analyze-geometry --dataset coco
uv run modality-gap report
uv run python -m unittest discover -s tests -v
```

Use `--dataset flickr` for the other dataset. Analysis reads saved embeddings;
`report` writes `reports/RESULTS.txt`. Inference commands (`embed`, `sweep`,
`followup`, `run`) load models and must be requested explicitly while the study
is paused.

Checkpoints and downloaded data remain local and git-ignored. The model papers are
`docs/pdf/2601.04720v2.pdf` (Qwen) and `docs/pdf/2610.37364v2.pdf` (EmbeddingGemma).
Earlier side experiments were removed from the working tree; their code is in git history
(commit 99bab97, `experiments/`).

Notebooks (`uv sync --group notebook`): `notebooks/experiments.ipynb` runs every pipeline
stage through the package (data and inference are off by default; cached analyses run and are
checked against the committed numbers). `notebooks/figures.ipynb` only reads the result JSON and
writes `paper/figures/` and `paper/tables/`. Build the
paper with `cd paper && latexmk main.tex`.

Do not create Markdown files unless explicitly requested by the user.
