# Paused experiment handoff — November 10, 2026

Paused at the user's explicit request. **Do not restart until asked to resume.**
The queue, active embedding process, report watcher, and `caffeinate` process were stopped.
No experiment processes remained when checked. No paid API calls were made during these follow-ups.

## What is saved

- Original COCO/Flickr pilot embeddings and analyses remain intact.
- Direct gap intervention for the original four models is complete on both datasets:
  `results/intervention.json` and `results/flickr/intervention.json`.
- Full follow-ups are complete for Qwen and CLIP on both datasets, plus SigLIP2 on COCO.
- SigLIP2 on Flickr has **7/8 complete conditions, 14 arrays**. Missing only
  `text__nonsense` and `image__nonsense`; the latter reuses baseline images.
  All three paired image/passage templates are already saved and analyzed.
- EmbeddingGemma, Jina and GME full follow-ups have not started on either dataset.
- Qwen, CLIP, SigLIP2 and GME smoke tests completed. GME's baseline smoke test retrieved the correct
  image for all 40 captions among 8 images. EmbeddingGemma and Jina smoke tests remain queued.

Saved outputs:

| File/directory | Contents |
|---|---|
| `FOLLOWUP_RESULTS.md` | Readable report, including partial SigLIP2 Flickr results and paused status |
| `results/followup_analysis.json` | COCO follow-up analyses |
| `results/flickr/followup_analysis.json` | Flickr analyses, including the 7-condition SigLIP2 checkpoint |
| `results/followup/*.npz` | COCO raw follow-up embeddings, with model metadata in adjacent JSON files |
| `results/flickr/followup/*.npz` | Flickr raw follow-up embeddings and metadata |
| `results/followup_smoke/` | Small validation checkpoints, including GME |
| `results/followup_status.json` | Queue state marked `paused`, saved-array inventory |
| `results/followup_status_before_pause.json` | Last queue status before stopping |
| `results/followup_checkpoint_manifest.json` | Pause-time SHA-256 hashes, shapes, sizes and norm ranges for all 6 full/partial follow-up NPZ files |
| `results/snapshots/2026-11-10-paused/` | Frozen copies of the reports and analysis/status JSON at pause time |
| `logs/followup_*.log`, `logs/smoke_*.log` | Detailed timing and model logs |

Every saved follow-up array was read successfully and checked for finite values and near-unit norms.
Copied pilot baseline embeddings retain their original precision, including small bfloat16 norm rounding;
they were preserved without alteration. Partial work inside the interrupted condition was not saved and
will be recomputed. Completed conditions will be reused.

## Findings so far

1. **Direct vector intervention:** adding one gap vector estimated on disjoint training images improves
   Qwen text-to-image R@1 by **2.95 percentage points on COCO** (95% CI +1.55 to +4.40) and
   **4.25 points on Flickr** (+3.05 to +5.45). Ten equal-length orthogonal random controls do not
   reproduce those gains. Gemini and EmbeddingGemma decline; Jina's effect is small and less consistent.
   Evaluation uses 200-image held-out galleries, unlike the pilot's 400-image gallery. Confidence intervals
   bootstrap image clusters, conditional on the fixed split/gallery. This does not establish mediation of
   instruction effects or the training-time cause of the gap.
2. **Paired Qwen wording:** changing only `passage` to `image` changes text's projected position by
   about **28–61% of the baseline gap**, consistently across three templates and both datasets.
3. **Images also respond to instructions:** applying the `find_image` instruction to both modalities
   reduces Qwen's actual centroid distance from **0.402 to 0.275 on COCO**, and **0.391 to 0.298 on Flickr**.
   Responses depend on the instruction: do not equate projected movement with Euclidean gap closure.
4. **Dual encoder comparison:** CLIP's paired projected effects are much smaller and template dependent;
   SigLIP2's are near zero and mixed in sign. Both can retrieve better with `image` than `passage` wording
   even without a consistent corresponding gap movement. Full tables are in the report.

Interpretation limits: GME and Qwen share a model family, so architecture remains confounded with training.
Wrong captions in the original control were resampled from the same corpus. Near-zero *average* gap
movement is expected from similar marginal distributions; it does not establish that individual semantics
cannot affect gap position. Gemini's original role-effect claim was already corrected to mostly a
prefix-versus-no-prefix effect. Its instruction sweep was COCO only.

## Resume the full queue

From a terminal on this Mac, after explicit authorization to resume:

```sh
cd /Users/ooferdoodles/projects/gatech-2026fall/nlp/CS4650_Final_Course_Project/experiments/modality-gap-encodes
caffeinate -i ../georc-hallucination-distance/.venv/bin/python scripts/run_followups.py
```

The runner skips saved conditions automatically, isolates each model in a fresh process, and uses a lock
to prevent duplicate queues. It revisits completed models to check their checkpoints, then finishes SigLIP2
Flickr and runs EmbeddingGemma, Jina and GME on both datasets. At the end it reruns the direct intervention
analysis to include the newly added models and regenerates the report. Existing status JSON is replaced
by the new run's status; the frozen pause snapshot preserves the earlier status.

Run on the Mac GPU, **one model at a time** (this machine has 16 GB unified memory). In an agent sandbox,
MPS was unavailable; GPU runs required execution outside the sandbox. Avoid accidentally starting a long
CPU run. All model inference in this queue is offline and free; Gemini is excluded.

Optional live report refresh in a separate terminal:

```sh
../georc-hallucination-distance/.venv/bin/python scripts/s8_followup_report.py --watch
```

The runner also regenerates the report after each completed model and at the end. The watcher exits
immediately while the status is `paused`, so start it after starting the queue if desired.

## Resume just the interrupted job

### Local progress dashboard (added after resuming)

Open **http://localhost:8766** while the monitor is running. It refreshes every 5 seconds and shows overall
saved-step progress, individual dataset runs, per-condition checkpoints, the active model/condition and log tail.
The percentage counts saved text/image steps, not time; GME image steps take much longer than many earlier steps.
It reads checkpoint zip headers and logs without loading embedding arrays or making model/API calls.

To restart the dashboard if needed, from the experiment directory:

```sh
../georc-hallucination-distance/.venv/bin/python scripts/monitor.py --port 8766
```

The dashboard is separate from the experiment queue; closing its browser tab does not stop experiments.

### Interrupted SigLIP2 job

```sh
GAP_DATA=flickr HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  caffeinate -i ../georc-hallucination-distance/.venv/bin/python \
  scripts/s5_followup.py siglip2_so400m
GAP_DATA=flickr ../georc-hallucination-distance/.venv/bin/python scripts/s7_followup_analyze.py
../georc-hallucination-distance/.venv/bin/python scripts/s8_followup_report.py
```

These individual commands update embeddings/analyses but do not manage the queue's status JSON.
Use the full runner for automatic queue state management.

## Environment and implementation details for the next agent

- Normal models: `../georc-hallucination-distance/.venv/bin/python`.
- GME: `envs/gme/.venv/bin/python` (Python 3.12, Transformers 4.51.3,
  sentence-transformers 4.1.0; dependencies/lockfile in `envs/gme/`).
- GME wrapper fixes in `scripts/wrappers.py`: omit a second dtype argument because remote code hardcodes
  float16; resolve the pinned cached snapshot before loading because the custom constructor drops tokenizer
  revision arguments; pass image **paths**, not PIL objects, to avoid ST 4.1's dictionary length-sort error.
- Pinned GME weights and processors are fully downloaded in the Hugging Face cache. Do not update revisions
  or shared libraries just to resume. Original model revisions and prompt conditions are recorded in metadata.
- Jina monkeypatches sentence-transformers process-wide; retain separate processes per model.
- The SigLIP2 Flickr run slowed markedly: COCO took ~14 minutes, whereas Flickr had taken ~57 minutes
  before stopping. No exception was recorded. System free memory was ~17% during the slowdown, but its
  cause was not established. GME image inference is also slow; do not promise the original short ETA.
- `s5_followup.py`: checkpointed embeddings; `s6_intervene.py`: cross-fitted geometric interventions;
  `s7_followup_analyze.py`: complete-condition analysis; `s8_followup_report.py`: readable report.
- The earlier original-four intervention files have **not yet been expanded** to CLIP/SigLIP2/GME.
  The full runner does that at its end. Do not describe that expanded intervention as already finished.
- Do not delete `georc-hallucination-distance/`: it supplies the shared environment/wrappers and API cache.
- NPZ follow-up checkpoints and logs are gitignored local artifacts. Preserve them; they are not backed up
  by git. No commit or remote upload was performed.
