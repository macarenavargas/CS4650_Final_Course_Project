| model | win vs paraphrased | win vs hallucinated | win vs halluc. (len-matched) | win vs same-country | win vs diff-country | P[halluc_trunc closer than same-country] | AUROC expert vs halluc_trunc: raw / z / retrieval | text-only AUROC |
|---|---|---|---|---|---|---|---|---|
| embeddinggemma_2 | 0.48 [0.38, 0.58] | 0.90 [0.82, 0.96] | 0.81 [0.73, 0.89] | 0.86 [0.78, 0.92] | 0.98 [0.94, 1.00] | 0.55 | 0.81 / 0.82 / 0.85 | 1.00 |
| qwen3_vl_embedding_2b | 0.73 [0.63, 0.82] | 0.61 [0.50, 0.70] | 0.62 [0.55, 0.70] | 0.75 [0.65, 0.83] | 0.94 [0.90, 0.98] | 0.71 | 0.60 / 0.60 / 0.76 | 1.00 |
| jina_v5_omni_small | 0.57 [0.46, 0.67] | 0.58 [0.50, 0.66] | 0.48 [0.40, 0.57] | 0.73 [0.63, 0.81] | 0.93 [0.88, 0.97] | 0.73 | 0.49 / 0.49 / 0.74 | 1.00 |
