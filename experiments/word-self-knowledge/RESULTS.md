# Do LLMs know when they don't know a word? Preliminary results (2026-11-08)

All local and free. Exposure = whole-word count in the model's own pretraining data (olmo-mix-1124, infini-gram).
Words: 401 NEO-BENCH neologisms with definitions (2020–23) + 232 invented words with zero corpus hits
(98 opaque character-n-gram fakes, 134 compositional fakes such as stem + "-core"/"-maxxing").

## OLMo-2-0425-1B-Instruct

Behavior on 'What does the word "X" mean?' (regex detector: unfamiliarity flagged vs confident;
validated against blind subagent labels on 150 answers: 97% agreement, kappa 0.94):

| words | n | flags unfamiliar | confident | probe familiarity |
|---|---|---|---|---|
| fake, opaque | 98 | 92% | 8% | 0.16 |
| fake, compositional | 134 | 84% | 16% | 0.02 |
| real, <=100 hits | 47 | 66% | 34% | ~0.22 |
| real, 101–10k | 175 | 59% | 41% | 0.54 |
| real, >10k | 179 | 20% | 80% | 0.90 |

- Flagging falls with exposure: Spearman rho = -0.43 (p < 1e-18).
- Confident answers on real words with <=10k hits (subagent-judged vs gold definition, n=91): 30% correct, 30% partial, 41% wrong.
- Probe (layer 9, familiar >10k vs fake): CV AUROC 0.98, against 0.80 for surface features (token count, length).
  On held-out real words, probe score vs log exposure: rho = 0.47, or 0.31 after regressing out the surface features.
- Of the 45 confident answers on fake or <=100-hit words, the probe rated 39 as unfamiliar.
- The probe does NOT predict which confident real-word answers are wrong (AUROC 0.42).
- Unusable for this 1B model: the "say I don't know" prompt (it abstains on 95% of even familiar words) and the
  MCQ (24% accuracy on familiar words).

Steering (add alpha * (mean_familiar − mean_fake) at layer 9, on the word's tokens only; outputs stay fluent):

| condition | real >10k flags | real <=100 flags | fakes flag |
|---|---|---|---|
| familiarity −1.5 | 32% | 82% | 85–95% |
| none | 22% | 66% | 85% |
| familiarity +1.5 | 12% | 48% | 80–85% |
| random ±1.5 | 22% / 22% | 73% / 59% | 80–95% |

- Real <=100, −1.5 vs +1.5: 36/44 vs 21/44 (Fisher p = 0.002); a random direction gives p = 0.26.
- Real >10k: p = 0.06 (random: p = 1.0).
- Fakes barely move. The direction causally shifts admission for real words but cannot make the model bluff on fakes.

## OLMo-2-1124-7B-Instruct (4-bit MLX), same 633 words

| words | flags unfamiliar | confident | MCQ acc | probe familiarity |
|---|---|---|---|---|
| fake, opaque | 93% | 7% | – | 0.08 |
| fake, compositional | 96% | 4% | – | 0.01 |
| real, <=100 hits | 70% | 30% | 47% | ~0.25 |
| real, 101–10k | 65% | 35% | 54% | 0.59 |
| real, >10k | 17% | 83% | 83% | 0.95 |

- Flagging vs exposure: rho = -0.51 (1B: -0.43). MCQ P("I don't recognize") vs exposure: rho = -0.51.
- Probe (layer 15): CV AUROC 0.993 vs a surface baseline of 0.80. Held-out real words, score vs exposure:
  rho = 0.55, or 0.42 after removing surface features.
- The probe predicts whether the model admits ignorance on unknown words: AUROC 0.84 (1B: 0.68).
- Of 26 confident answers on fake or <=100-hit words, the probe rated 20 as unfamiliar. Examples: "gigfluencer emerged
  in the early 2010s", "wibta = would you be the attoner".
- Recognition without recall: of the 177 real words the 7B calls unfamiliar in open answers, MCQ is correct on 69
  (39%; chance 20%, p = 5e-9). When it commits to a definition, it is right 85% of the time.
  - For fakes, it commits to a definition after flagging only 20 of 220 times.
  - Confound check, the word-part (char 4-gram) overlap baseline: it gets 44% of these right. On the 99 flagged words
    where overlap points to a wrong option, the 7B still gets 35% right (35/42 when it commits), so part of the effect
    survives. A semantic decomposition confound is not ruled out.
- The "say I don't know if unsure" prompt still over-abstains: 66% even on >10k words.

## Scripts
s1_build_words.py (words + exposure) · s2_run_model.py / s2_run_mlx.py (behavior + hidden states) ·
s3_analyze.py (tables + probe) · s4_steer.py (steering) · data/validate/ (subagent labels)
