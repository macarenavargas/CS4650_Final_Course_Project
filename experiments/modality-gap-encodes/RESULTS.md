# What does the image-text gap encode? Pilot (2026-11-09)

Data: 400 COCO Karpathy-test images × 5 human captions = 2,000 captions, plus scripted edits (no LLM).
Models: Gemini Embedding 2 (API, ~360 calls) and three local models: EmbeddingGemma-2, Qwen3-VL-Embedding-2B,
Jina v5 omni small. Prompting follows each model's docs. Captions use document mode unless stated (images
have no prompt); "query mode" re-embeds the captions with each model's documented query convention.

Gap direction g = mean(image) − mean(caption). "Gap closed" = mean shift of the edited caption along g, as a
fraction of the image-text distance along g (+ = toward images). Edits are paired per caption.

| | Gemini 2 | Qwen3-VL-Emb | EmbeddingGemma-2 | Jina v5 |
|---|---|---|---|---|
| gap norm (doc mode) | 0.65 | 0.40 | 0.38 | 0.72 |
| matched image-caption cos | 0.43 | 0.53 | 0.75 | 0.41 |
| R@1 text→image / image→text | .86/.94 | .76/.90 | .81/.90 | .76/.84 |
| **query mode: gap closed** | **+53%** | **+61%** | **+29%** | **+12%** |
| query mode: share of the move along g | 0.60 | 0.56 | 0.34 | 0.26 |
| query mode R@1 t2i | .84 | .80 | .83 | .77 |
| wrong caption (mismatch): gap closed | 0.0% | 0.1% | 0.0% | 0.1% |
| half the words | −1% | **−29%** | +5% | +4% |
| + second caption (more detail) | −3% | +4% | −5% | 0% |
| lowercase, no punctuation | +1% | −1% | **+12%** | +1% |
| "A photo of …" | +1% | +13% | −4% | 0% |
| + off-topic sentence | −5% | −2% | 0% | **+8%** |
| within-image rho(caption length, gap position) | +0.16 | +0.22 | −0.04 | 0.00 |
| within-image rho(gap position, matched cos) | +0.09 | +0.57 | +0.13 | +0.20 |
| R@1 t2i after removing g / after centering | .84/.84 | .81/.81 | .79/.81 | .77/.77 |

Findings
1. The task instruction is the biggest mover along the gap in all four models. Marking captions as search
   queries closes 12–61% of the gap. Content and style edits move them under ~13% (Qwen's truncation is the one
   exception). Retrieval barely changes, because all captions shift together.
2. The gap axis is blind to whether the text matches the image. Swapping in another image's caption changes
   the gap position by about 0.0% in every model, while matched cosine drops by 0.18–0.45.
3. Only Qwen3-VL-Embedding behaves as information imbalance predicts. In Qwen, fewer words move captions away
   from images (−29%), longer captions sit closer, and gap position tracks match quality (rho 0.57). In the
   other three models, content edits barely move captions along the gap, and surface form matters more
   (EmbeddingGemma: casing; Jina: an off-topic sentence).
4. Removing the gap direction or centering changes R@1 by at most ±0.05, so the gap is largely harmless for
   retrieval in these models.

Caveats: one dataset (COCO), 400 images; a single scripted template per edit; query-mode instructions differ
by model (each is its documented one), so the cross-model magnitudes are not directly comparable.

**Correction (from the sweep below):** For Gemini, the pilot's document-mode baseline was the raw caption, not the
documented document format (`title: none | text: …`). Under the documented format Gemini's gap closes ~50% already,
and query vs document differs by only ~3 points. So for Gemini, finding 1 is a prefix-vs-no-prefix effect, not a role effect.

## Instruction sweep (COCO; scripts/s3_sweep.py, s4_sweep_analyze.py)

The original captions are re-embedded under 10–17 instructions per model; images stay fixed. Instructions use each
model's own mechanism: Qwen's free-text instruction slot, EmbeddingGemma's and Gemini's `task: … | query:` prefixes,
and Jina's adapters plus `Query:`/`Document:`. "intext" controls put the same words inside the caption.

| Model | What moves text toward images | Gap closed (range) | Same words placed inside the caption | Shift directions shared? | r(gap closed, R@1) across instructions |
|---|---|---|---|---|---|
| Qwen3-VL-Emb | The **meaning** of the instruction. Image/visual instructions pull toward images ("Find an image…" +61%, "Imagine the scene…" +26%). Text-only tasks push away (similar text −35%, classify/cluster/sentiment −30 to −37%). | −37% … +61% | Same effect (+57% vs +61%) | No (mean cos +0.08) | **+0.77** |
| EmbeddingGemma-2 | The **query-format marker**, regardless of meaning. Any `task: … \| query:` prefix moves +5 to +29%, a nonsense task +14%, bare `query: ` +45%. | −1% … +45% | Much weaker (+6% vs +29%) | Weakly (+0.27) | +0.54 |
| Jina v5 omni | The **`Query:` role marker**, regardless of meaning (+12 to +14%, nonsense included). Other adapters reshape the space instead (classification adapter: R@1 0.13). | −8% … +19% | Much weaker (+2–4%) | Weakly (+0.14) | +0.83 (n = 6) |
| Gemini Embedding 2 | **Any structured prefix**, including the documented document format and nonsense, moves text about halfway, along nearly one shared direction. | +45% … +84% | n/a | **Yes (+0.85; PC1 86%)** | **−0.53** |

## Flickr30k replication (400 images × 5 captions, Karpathy 1k test split; GAP_DATA=flickr)

- **Sweep:** the gap-closed values for each condition replicate COCO almost exactly. Correlation across conditions is
  r = 0.998 for Qwen, 0.994 for EmbeddingGemma and 0.988 for Jina; the largest difference is 4.9 points. The correlation
  between gap position and R@1 also replicates (Qwen 0.76, EmbeddingGemma 0.54, Jina 0.58).
- **Edits and query mode:** these replicate too.
  - Query mode closes the gap by: Gemini +52%, Qwen +62%, EmbeddingGemma +27%, Jina +13%.
  - A mismatched caption moves the gap position by about 0% in every model.
  - Truncating Qwen captions moves them −26% (away from images).
  - Within an image, Qwen's longer captions sit closer to the images (rho +0.38); gap position tracks matched cosine (rho +0.49).
- **Differences from COCO:**
  - EmbeddingGemma: caption length and gap position are now *negatively* related within an image (rho −0.22 vs −0.04 on COCO).
  - Qwen: removing the gap direction *improves* R@1 text→image from 0.83 to 0.88 (COCO: 0.76 to 0.81). Removing the gap
    is still at most a few points for the other models.
- **Not run on Flickr:** the Gemini sweep (COCO only).

## Updated summary

How far text sits along the gap is set mainly by the instruction or input format, not by what the text says
(a wrong caption moves it about 0%). But the mechanism depends on the model's architecture:
- **Qwen** (LLM-based, free-text instructions): the *meaning* of the instruction, toward images or text.
- **EmbeddingGemma and Jina** (fixed formats): a *role marker*.
- **Gemini**: *any prefix* at all.

Gap position predicts how well an instruction suits cross-modal retrieval in the three open models, but not in Gemini.

**Spend for this round:** Gemini ~32k texts + 400 images ≈ **$0.18 if billed** (approved ~$0.20). Local models: $0.

**Bug found and fixed:** Jina v5's remote code monkeypatches `SentenceTransformer.encode` process-wide, which breaks
image inputs for any model loaded after it in the same process. Scripts now load Jina last, and the runner uses one
process per model. Text-only results were unaffected (verified, cos ≥ 0.996).

## Follow-ups resumed 2026-11-10

See [FOLLOWUP_RESULTS.md](FOLLOWUP_RESULTS.md) for the generated report and queue status.
The direct intervention is complete for the original four models on both datasets. At a prescribed shift of one
training-fold gap vector toward images, Qwen improves text-to-image R@1 by **2.95 percentage points on COCO**
(image-cluster bootstrap 95% CI +1.55 to +4.40) and **4.25 points on Flickr** (+3.05 to +5.45). Ten orthogonal
random-direction controls of equal length do not reproduce this improvement. Gemini and EmbeddingGemma decline;
Jina's effect is smaller and less consistent. Directions are estimated on disjoint image folds; evaluation uses
200-image galleries, so absolute R@1 values differ from the original 400-image experiment. These intervals are
conditional on the chosen split/gallery. This tests the vector intervention, not mediation of instruction effects.

The paired image/passage wording tests, instructed images, GME, CLIP and SigLIP2 expansion are checkpointed under
`results/followup/` (and `results/flickr/followup/`). The queue analyzes each completed model and updates the report.
No new Gemini API calls are made.

**Interpretation qualifications:** Architecture is still confounded with model training, and GME and Qwen share a
model family. Also, mismatched captions were resampled from the same corpus, so near-zero *average* gap movement
is expected from their similar marginal distribution. It does not demonstrate that individual caption semantics
never affect gap position. The earlier broad content-independence claims should be read with that limitation.
