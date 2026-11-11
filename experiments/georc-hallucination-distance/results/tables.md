| model | win vs paraphrased | win vs hallucinated | win vs halluc. (len-matched) | win vs same-country | win vs diff-country | P[halluc_trunc closer than same-country] | AUROC expert vs halluc_trunc: raw / z / retrieval | text-only AUROC |
|---|---|---|---|---|---|---|---|---|
| gemini_embedding_2 | 0.82 [0.78, 0.86] | 0.95 [0.93, 0.97] | 0.92 [0.89, 0.94] | 0.94 [0.92, 0.96] | 0.99 [0.99, 1.00] | 0.56 | 0.87 / 0.90 / 0.87 | 1.00 |
| embeddinggemma_2 | 0.50 [0.45, 0.55] | 0.91 [0.88, 0.93] | 0.80 [0.76, 0.84] | 0.84 [0.81, 0.88] | 0.97 [0.95, 0.98] | 0.59 | 0.76 / 0.79 / 0.85 | 1.00 |
| qwen3_vl_embedding_2b | 0.76 [0.71, 0.81] | 0.58 [0.53, 0.63] | 0.58 [0.54, 0.63] | 0.76 [0.71, 0.80] | 0.93 [0.90, 0.95] | 0.69 | 0.57 / 0.59 / 0.77 | 1.00 |
| jina_v5_omni_small | 0.54 [0.48, 0.59] | 0.59 [0.54, 0.63] | 0.47 [0.43, 0.52] | 0.73 [0.69, 0.78] | 0.90 [0.88, 0.93] | 0.75 | 0.48 / 0.47 / 0.75 | 1.00 |
