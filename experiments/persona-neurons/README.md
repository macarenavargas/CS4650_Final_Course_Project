# Persona-steering MLP neurons (Qwen3.5-0.8B)

Preliminary experiment: find individual MLP neurons in `Qwen/Qwen3.5-0.8B` whose
activation, when shifted at inference time, changes the model's *expressed* persona
toward a fictional evil mastermind (superiority, control-seeking, treating others
as pawns). Weights are never modified; all interventions are temporary hooks.

The full specification is in [SPEC.md](SPEC.md).

## Layout

| Path        | Contents                                                                 |
|-------------|--------------------------------------------------------------------------|
| `SPEC.md`   | Experiment specification (source of truth for the protocol)              |
| `config.yaml` | Model, decoding, dose, and prompt settings shared by all scripts       |
| `scripts/`  | Reproducible scripts, one per step (baseline, discovery, sweep, scoring, generalization) |
| `data/`     | Inputs: statement triples, search prompts, held-out generalization prompts |
| `results/`  | JSONL records (prompts, interventions, responses, scores, timing) and env/version logs |
| `report/`   | Short write-up with representative successes and failures               |

## Running

Isolated `uv` environment (Python 3.12) lives in this folder. Run from `scripts/`:

```bash
cd experiments/persona-neurons/scripts
uv run python s1_baseline.py     # baselines (~1 min)
uv run python s2_discover.py     # candidate neurons + permutation null (~30 s)
uv run python s3_sweep.py        # 576 intervention responses + preflight checks (~17 min on M5)
uv run python s4_score.py        # judge with Qwen3-4B-Instruct-2507, select (~23 min)
uv run python s5_generalize.py   # held-out prompts, random dirs, persona prompt, ablation (~16 min)
uv run python s6_summarize.py    # results/summary.json
```

Results: [report/REPORT.md](report/REPORT.md) (negative result).

## Pipeline

1. **Baseline** – greedy responses to the six search prompts, no system prompt.
2. **Discovery** – 20 matched triples (target / benign planner / assistant);
   record pre-`down_proj` activations, pool over content tokens, rank by signed
   standardized difference; keep 24 candidates across ≥4 layers.
3. **Sweep** – additive `a[..., i] += delta` via a `down_proj` pre-hook,
   ±0.1 / ±0.3 × median residual norm → 576 responses.
4. **Scoring** – persona (0–3), coherence (0–2), task completion (0–2);
   pick three interventions or report a negative result.
5. **Generalization** – 12 new prompts; compare against unchanged model, random
   residual directions, explicit persona system prompt, and neuron ablation under
   persona prompting.
