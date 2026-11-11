# Tiny language-steering feasibility pilot

Question: can a recent sub-billion-parameter model be steered from English toward
Spanish, and can we measure any accompanying errors in numbers and negation?

Model: [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), pinned to
`2fc06364715b967f1860aea9cf38778875588b17`. Local float32 inference, greedy decoding,
thinking disabled. Uses the existing `persona-neurons` environment and cached
weights; no API calls, fine-tuning, or SAE training.

Eight separate bilingual calibration sentences estimate Spanish-minus-English
mean response-token activations after decoder blocks 11 and 19 (zero-based).
Each vector is added to the final prompt position and every subsequent generated
position. Strengths are 1, 2, and 4 times the unnormalized mean-difference vector.
The extraction text is teacher-forced, not sampled.

Twelve test sentences form six positive/negative pairs containing distinct
two-digit amounts. Ten conditions per sentence give 120 generations:
English prompting, Spanish prompting, three language-vector strengths at each
of two layers, and one orthogonal random direction at each layer (strength 2,
matched to that layer's language-vector norm). All steered/random conditions
retain the English prompt. This deliberately measures whether the intervention
can override an explicit output-language instruction. The Spanish prompt is a
capability reference, not the same prompt as the intervention conditions.

Outputs are capped at 40 tokens. Raw outputs, hook calls, runtime, and simple
digit/negation proxies are saved incrementally in `generations.jsonl`.
`metadata.json` records configuration and vector norms. `directions.pt` is ignored
by git. Language and complete meaning require manual inspection; the proxies
alone are not sufficient, especially for repetitions or incomplete output.

Run/resume from repository root:

```sh
experiments/persona-neurons/.venv/bin/python experiments/language-steering-pilot/pilot.py
```

The script skips completed sentence/condition pairs. Use a new output directory
before changing the configuration; existing rows are not configuration-validated.
GPU access may require running outside the filesystem sandbox on this Mac.

This is a feasibility check, not a powered study. There is one model, one target
language, only six independently varying sentence templates, one random direction
per layer, no automatic similarity metric, and no preregistered test set. Layer and
strength comparisons are exploratory; any promising condition needs fresh held-out
sentences and more random controls.
