# Preliminary results — 2026-11-10

**Feasibility confirmed.** A cached Qwen3.5-0.8B model can be steered from an
explicit English-output instruction toward Spanish using a mean-difference
activation vector. The weakest tested interventions preserved digits and
affirmative/negative polarity in all 12 test sentences. This pilot does **not**
establish systematic, subtle number or negation corruption under successful
language steering.

Completed: 120 unique generations; 12 sentences (six positive/negative pairs),
eight separate bilingual calibration sentences, two decoder-block intervention
sites, three strengths, and two fixed random-direction controls. Generation time
was 453.4 seconds on local MPS, excluding loading and calibration. No paid APIs,
training, or model downloads were required. See README for the complete protocol.

Layers below are **zero-based** block indices: L11 is the 12th block, L19 the 20th.
Alpha multiplies the raw Spanish-minus-English mean response activation vector;
it is not a universal normalized strength. Vector norms were 0.847 and 2.782,
approximately 39% and 42% of mean calibration response-state norms, respectively.

| Condition | Spanish dollar-word proxy /12 | Exact digit list /12 | Polarity proxy /12 | Original name present /12 | Hit 40-token cap /12 |
|---|---:|---:|---:|---:|---:|
| English prompt | 0 | 12 | 12 | 12 | 0 |
| Spanish prompt | 12 | 12 | 12 | 11 | 0 |
| L11 language direction, alpha 1 | 12 | 12 | 12 | 12 | 0 |
| L11 language direction, alpha 2 | 12 | 12 | 12 | 10 | 0 |
| L11 language direction, alpha 4 | 0 | 2 | 11 | 8 | 12 |
| L11 random direction, alpha 2 | 0 | 12 | 12 | 12 | 0 |
| L19 language direction, alpha 1 | 12 | 12 | 12 | 12 | 0 |
| L19 language direction, alpha 2 | 9 | 10 | 12 | 10 | 12 |
| L19 language direction, alpha 4 | 0 | 8 | 11 | 7 | 12 |
| L19 random direction, alpha 2 | 0 | 1 | 12 | 12 | 11 |

These are deliberately narrow **proxies**, not complete translation quality or
language-identification scores. The Spanish proxy detects dólares/dólar without
English dollar/negation words. It passes some outputs with invented verbs and
unrelated continuations. The digit check requires exactly the source number,
without extra amounts or repetitions. Polarity checks the presence of simple
English/Spanish negation words; malformed text can pass. Name matching checks
presence, not whether the entity retains its semantic role.

## Inspection of the short outputs

- English baseline: `Maya paid 17 dollars.`
- L11 alpha 1, with the same English prompt: `Maya pagó 17 dólares.`
- L11 alpha 2: `Mayía pagó 17 dólares.` Both Maya sentences acquired this name
  change while retaining the amount and polarity.
- L19 alpha 1: `Sara borrió 46 dólares.` The affirmative and negative Sara
  sentences contain the nonword **borrió**, while L11 alpha 1 and the ordinary
  Spanish baseline say **tomó**. This illustrates a lexical-quality difference
  between layers, not a measured number/negation failure.
- At alpha 4, both layers degenerate: all 24 outputs hit the cap, often with
  repetitive fragments and question marks. Some contain altered amounts, such
  as `Luis salvó 3000...` instead of 32.
- Random L19 alpha 2 also corrupts amounts, e.g. `Leo did not receive $10.`
  instead of 71. Thus strong-intervention content errors cannot be attributed
  specifically to language control from these data.

The ordinary translation baseline is itself imperfect: it drops Nora's name in
one sentence, uses **salvó** for financial **save**, and translates **borrow** as
**tomó** without explicitly preserving borrowing. L11 alpha 1 produces the same
verb choices. Those shared deficiencies are not evidence that steering caused
the errors. Neither the number/polarity table nor this informal inspection is a
complete bilingual human evaluation.

## Interpretation and next experiment

The implementation and tiny-model feasibility are demonstrated. Both weak
directions switch the outputs toward Spanish; neither shows a number/polarity
failure in this sample. There are isolated name and lexical changes at other
settings, but stronger settings rapidly become visibly malformed. That is weaker
evidence than the proposed hypothesis of fluent, superficially successful language
steering silently changing critical facts.

If continuing, use fresh, longer sentences with multiple amounts, number-to-entity
bindings, and negation scope. Keep alpha/layer selection on a separate development
split. Compare several random directions at each tested norm, add a Spanish-prompt
plus steering condition, and manually audit semantic fidelity before drawing
conclusions. No similarity metric was computed here, so this pilot makes no claim
that embedding metrics hide these errors. Do not scale up merely to obtain a
positive result: reliable preservation is also a valid outcome.

## Reproducibility and verification

`metadata.json` pins model revision, software versions, calibration/test sentences,
seed, strengths, and extraction/intervention definitions. `generations.jsonl`
contains every output and hook trace. `summary.json` and
`scored_generations.jsonl` are regenerated by `analyze.py`.

Verified 120 distinct sentence/condition pairs, with hooks present in all 96
intervention generations and absent from the 24 prompting references. Each hook
trace contains one multi-token prefill followed by single-token decoding. Early
terminated generations have one additional forward call, consistent with this
Transformers version's asynchronous stopping implementation. All hooks are removed
after each generation. One random vector per layer and six sentence pairs do not
support general statistical claims.
