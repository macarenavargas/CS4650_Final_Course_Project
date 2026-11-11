# Follow-up experiments

Updated: 2026-11-10T22:48:11.873200+00:00

Local computation only; no new Gemini API requests.

## Direct gap intervention

The direction is estimated on the other half of the images (two fixed folds, seed 4650). Each evaluation gallery contains 200 images and its 1000 captions. Alpha=1 adds the training-fold centroid difference to every held-out text, then normalizes. This is a prescribed intervention, not a tuned optimum. Confidence intervals bootstrap images and their captions together (2000 draws); they are conditional on this fold split and gallery. Random controls are ten shifts orthogonal to the gap with equal length before normalization.

| Dataset | Model | Base R@1 | Shifted R@1 | Change (pp), 95% CI | Random change range (pp) |
|---|---|---:|---:|---|---|
| coco | qwen3_vl_embedding_2b | 0.842 | 0.871 | +2.95 [+1.55, +4.40] | -0.70 to -0.10 |
| coco | embeddinggemma_2 | 0.867 | 0.849 | -1.75 [-3.00, -0.55] | -1.45 to -0.30 |
| coco | gemini_embedding_2 | 0.901 | 0.882 | -1.85 [-2.95, -0.80] | -0.80 to +0.30 |
| coco | jina_v5_omni_small | 0.825 | 0.819 | -0.60 [-2.25, +1.10] | -1.80 to -0.30 |
| flickr | qwen3_vl_embedding_2b | 0.869 | 0.912 | +4.25 [+3.05, +5.45] | -0.65 to +0.30 |
| flickr | embeddinggemma_2 | 0.932 | 0.920 | -1.15 [-2.05, -0.35] | -1.45 to -0.30 |
| flickr | gemini_embedding_2 | 0.960 | 0.932 | -2.75 [-3.85, -1.75] | -0.85 to -0.25 |
| flickr | jina_v5_omni_small | 0.916 | 0.903 | -1.30 [-2.35, -0.30] | -2.25 to +0.00 |

Qwen's improvement replicates on both datasets and exceeds these random-direction controls. Closing the gap is not a universal retrieval improvement. These results establish effects of this vector intervention; they do not show that the instruction-induced improvements are mediated by the gap or explain how training produced it.

## Paired instructions and model expansion

Three paired templates differ only in image versus passage. For Qwen and GME the same instruction is also applied to images. CLIP and SigLIP2 have no instruction slot: words are prepended to captions and images stay fixed. EmbeddingGemma's image interface is raw images under its documented convention; Jina tests its supported retrieval role prefixes. Projected closure and the actual centroid-distance norm are reported separately.

### coco: clip_vit_l14

Completed conditions: 8. Baseline gap norm: 0.835.

| Condition | Text-only projected closure | Both-modalities projected closure | Actual gap norm, both | R@1 fixed images | R@1 both instructed |
|---|---:|---:|---:|---:|---:|
| base | +0.0% | +0.0% | 0.835 | 0.660 | 0.660 |
| find_image | +4.0% | +4.0% | 0.882 | 0.646 | 0.646 |
| find_passage | +0.0% | +0.0% | 0.947 | 0.620 | 0.620 |
| retrieve_image | +1.8% | +1.8% | 0.878 | 0.638 | 0.638 |
| retrieve_passage | +0.6% | +0.6% | 0.931 | 0.609 | 0.609 |
| represent_image | +2.6% | +2.6% | 0.930 | 0.590 | 0.590 |
| represent_passage | +3.8% | +3.8% | 0.932 | 0.584 | 0.584 |
| nonsense | +7.9% | +7.9% | 0.933 | 0.580 | 0.580 |

Paired find, image minus passage: +4.0% of baseline gap [95% CI +3.8%, +4.2%].

Paired retrieve, image minus passage: +1.3% of baseline gap [95% CI +1.1%, +1.5%].

Paired represent, image minus passage: -1.2% of baseline gap [95% CI -1.3%, -1.1%].

### coco: embeddinggemma_2

Completed conditions: 3. Baseline gap norm: 0.381.

| Condition | Text-only projected closure | Both-modalities projected closure | Actual gap norm, both | R@1 fixed images | R@1 both instructed |
|---|---:|---:|---:|---:|---:|
| base | +0.0% | +0.0% | 0.381 | 0.807 | 0.807 |
| query | +28.6% | +28.6% | 0.342 | 0.831 | 0.831 |
| nonsense | +14.0% | +14.0% | 0.452 | 0.785 | 0.785 |

### coco: jina_v5_omni_small

Completed conditions: 2. Baseline gap norm: 0.717.

| Condition | Text-only projected closure | Both-modalities projected closure | Actual gap norm, both | R@1 fixed images | R@1 both instructed |
|---|---:|---:|---:|---:|---:|
| base | +0.0% | +0.0% | 0.717 | 0.759 | 0.759 |
| query | +12.3% | +11.1% | 0.695 | 0.768 | 0.765 |

### coco: qwen3_vl_embedding_2b

Completed conditions: 8. Baseline gap norm: 0.402.

| Condition | Text-only projected closure | Both-modalities projected closure | Actual gap norm, both | R@1 fixed images | R@1 both instructed |
|---|---:|---:|---:|---:|---:|
| base | +0.0% | +0.0% | 0.402 | 0.762 | 0.762 |
| find_image | +60.7% | +75.1% | 0.275 | 0.798 | 0.801 |
| find_passage | +31.9% | +69.4% | 0.275 | 0.788 | 0.767 |
| retrieve_image | +48.9% | +91.7% | 0.325 | 0.794 | 0.787 |
| retrieve_passage | -11.5% | +78.6% | 0.272 | 0.721 | 0.778 |
| represent_image | +54.5% | +63.6% | 0.265 | 0.792 | 0.776 |
| represent_passage | +13.2% | +54.5% | 0.321 | 0.777 | 0.758 |
| nonsense | -12.8% | +61.2% | 0.261 | 0.730 | 0.806 |

Paired find, image minus passage: +28.8% of baseline gap [95% CI +28.4%, +29.2%].

Paired retrieve, image minus passage: +60.4% of baseline gap [95% CI +59.8%, +61.1%].

Paired represent, image minus passage: +41.4% of baseline gap [95% CI +40.9%, +41.8%].

### coco: siglip2_so400m

Completed conditions: 8. Baseline gap norm: 0.980.

| Condition | Text-only projected closure | Both-modalities projected closure | Actual gap norm, both | R@1 fixed images | R@1 both instructed |
|---|---:|---:|---:|---:|---:|
| base | +0.0% | +0.0% | 0.980 | 0.767 | 0.767 |
| find_image | +0.9% | +0.9% | 1.014 | 0.768 | 0.768 |
| find_passage | +1.9% | +1.9% | 1.084 | 0.708 | 0.708 |
| retrieve_image | +1.9% | +1.9% | 1.071 | 0.757 | 0.757 |
| retrieve_passage | +2.3% | +2.3% | 1.109 | 0.685 | 0.685 |
| represent_image | +1.6% | +1.6% | 1.070 | 0.742 | 0.742 |
| represent_passage | +2.5% | +2.5% | 1.109 | 0.664 | 0.664 |
| nonsense | +7.3% | +7.3% | 1.023 | 0.732 | 0.732 |

Paired find, image minus passage: -0.9% of baseline gap [95% CI -1.1%, -0.8%].

Paired retrieve, image minus passage: -0.5% of baseline gap [95% CI -0.6%, -0.3%].

Paired represent, image minus passage: -0.9% of baseline gap [95% CI -1.0%, -0.8%].

### flickr: clip_vit_l14

Completed conditions: 8. Baseline gap norm: 0.801.

| Condition | Text-only projected closure | Both-modalities projected closure | Actual gap norm, both | R@1 fixed images | R@1 both instructed |
|---|---:|---:|---:|---:|---:|
| base | +0.0% | +0.0% | 0.801 | 0.741 | 0.741 |
| find_image | +2.6% | +2.6% | 0.854 | 0.737 | 0.737 |
| find_passage | -0.5% | -0.5% | 0.915 | 0.713 | 0.713 |
| retrieve_image | +1.2% | +1.2% | 0.849 | 0.717 | 0.717 |
| retrieve_passage | -0.0% | -0.0% | 0.901 | 0.692 | 0.692 |
| represent_image | +1.9% | +1.9% | 0.906 | 0.693 | 0.693 |
| represent_passage | +2.8% | +2.8% | 0.914 | 0.674 | 0.674 |
| nonsense | +7.4% | +7.4% | 0.916 | 0.662 | 0.662 |

Paired find, image minus passage: +3.1% of baseline gap [95% CI +3.0%, +3.3%].

Paired retrieve, image minus passage: +1.2% of baseline gap [95% CI +1.0%, +1.3%].

Paired represent, image minus passage: -0.9% of baseline gap [95% CI -1.0%, -0.8%].

### flickr: embeddinggemma_2

Completed conditions: 3. Baseline gap norm: 0.382.

| Condition | Text-only projected closure | Both-modalities projected closure | Actual gap norm, both | R@1 fixed images | R@1 both instructed |
|---|---:|---:|---:|---:|---:|
| base | +0.0% | +0.0% | 0.382 | 0.898 | 0.898 |
| query | +27.1% | +27.1% | 0.341 | 0.915 | 0.915 |
| nonsense | +10.5% | +10.5% | 0.450 | 0.899 | 0.899 |

### flickr: jina_v5_omni_small

Completed conditions: 2. Baseline gap norm: 0.667.

| Condition | Text-only projected closure | Both-modalities projected closure | Actual gap norm, both | R@1 fixed images | R@1 both instructed |
|---|---:|---:|---:|---:|---:|
| base | +0.0% | +0.0% | 0.667 | 0.867 | 0.867 |
| query | +13.2% | +12.1% | 0.642 | 0.863 | 0.864 |

### flickr: qwen3_vl_embedding_2b

Completed conditions: 8. Baseline gap norm: 0.391.

| Condition | Text-only projected closure | Both-modalities projected closure | Actual gap norm, both | R@1 fixed images | R@1 both instructed |
|---|---:|---:|---:|---:|---:|
| base | +0.0% | +0.0% | 0.391 | 0.831 | 0.831 |
| find_image | +62.1% | +77.5% | 0.298 | 0.858 | 0.873 |
| find_passage | +34.0% | +70.8% | 0.265 | 0.848 | 0.845 |
| retrieve_image | +50.1% | +87.1% | 0.327 | 0.861 | 0.847 |
| retrieve_passage | -10.6% | +77.9% | 0.277 | 0.803 | 0.853 |
| represent_image | +53.9% | +66.7% | 0.267 | 0.854 | 0.848 |
| represent_passage | +14.3% | +57.9% | 0.313 | 0.844 | 0.851 |
| nonsense | -13.1% | +59.8% | 0.271 | 0.816 | 0.877 |

Paired find, image minus passage: +28.1% of baseline gap [95% CI +27.7%, +28.4%].

Paired retrieve, image minus passage: +60.6% of baseline gap [95% CI +60.1%, +61.2%].

Paired represent, image minus passage: +39.6% of baseline gap [95% CI +39.2%, +40.0%].

### flickr: siglip2_so400m

Completed conditions: 8. Baseline gap norm: 0.962.

| Condition | Text-only projected closure | Both-modalities projected closure | Actual gap norm, both | R@1 fixed images | R@1 both instructed |
|---|---:|---:|---:|---:|---:|
| base | +0.0% | +0.0% | 0.962 | 0.861 | 0.861 |
| find_image | +1.2% | +1.2% | 0.988 | 0.854 | 0.854 |
| find_passage | +2.8% | +2.8% | 1.072 | 0.789 | 0.789 |
| retrieve_image | +4.0% | +4.0% | 1.067 | 0.843 | 0.843 |
| retrieve_passage | +3.5% | +3.5% | 1.107 | 0.778 | 0.778 |
| represent_image | +2.7% | +2.7% | 1.056 | 0.838 | 0.838 |
| represent_passage | +3.1% | +3.1% | 1.104 | 0.762 | 0.762 |
| nonsense | +5.9% | +5.9% | 1.015 | 0.821 | 0.821 |

Paired find, image minus passage: -1.6% of baseline gap [95% CI -1.8%, -1.4%].

Paired retrieve, image minus passage: +0.5% of baseline gap [95% CI +0.4%, +0.7%].

Paired represent, image minus passage: -0.4% of baseline gap [95% CI -0.5%, -0.3%].

## Queue status

State: running

- coco / qwen3_vl_embedding_2b: complete
- flickr / qwen3_vl_embedding_2b: complete
- coco / clip_vit_l14: complete
- flickr / clip_vit_l14: complete
- coco / siglip2_so400m: complete
- flickr / siglip2_so400m: complete
- coco / embeddinggemma_2: complete
- flickr / embeddinggemma_2: complete
- coco / jina_v5_omni_small: complete
- flickr / jina_v5_omni_small: complete
- coco / gme_2b: queued
- flickr / gme_2b: queued

## Interpretation limits

GME and Qwen share the Qwen model family; adding GME cannot by itself separate architecture from training data or objective. An architectural claim remains observational.

The original mismatched captions are resampled from other images in the same caption corpus. Their marginal embedding distribution is therefore similar, so near-zero average movement is expected even when individual captions change position. It is not independent evidence that semantic content never affects gap position. The original broad claim needs this qualification.
