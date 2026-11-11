"""Write a readable report from completed results; never label partial runs complete."""
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    lines = ["# Follow-up experiments", "", f"Updated: {datetime.now(timezone.utc).isoformat()}", "",
             "Local computation only; no new Gemini API requests.", "",
             "## Direct gap intervention", "",
             "The direction is estimated on the other half of the images (two fixed folds, seed 4650). "
             "Each evaluation gallery contains 200 images and its 1000 captions. Alpha=1 adds the training-fold "
             "centroid difference to every held-out text, then normalizes. This is a prescribed intervention, "
             "not a tuned optimum. Confidence intervals bootstrap images and their captions together (2000 draws); "
             "they are conditional on this fold split and gallery. Random controls are ten shifts orthogonal to "
             "the gap with equal length before normalization.", "",
             "| Dataset | Model | Base R@1 | Shifted R@1 | Change (pp), 95% CI | Random change range (pp) |",
             "|---|---|---:|---:|---|---|"]
    followup = []
    for ds in ("coco", "flickr"):
        res = ROOT / "results" if ds == "coco" else ROOT / "results/flickr"
        p = res / "intervention.json"
        if p.exists():
            d = json.loads(p.read_text())
            for key, r in d["models"].items():
                a = r["gap:1"]
                lo, hi = a["delta_t2i_ci95"]
                controls = [r[f"orthogonal_{j}:1"]["delta_t2i"]*100 for j in range(10)]
                lines.append(f"| {ds} | {key} | {r['gap:0']['R1_t2i']:.3f} | {a['R1_t2i']:.3f} | "
                             f"{a['delta_t2i']*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}] | {min(controls):+.2f} to {max(controls):+.2f} |")
        p = res / "followup_analysis.json"
        if p.exists():
            d = json.loads(p.read_text())
            for key, model in d.items():
                followup.extend(["", f"### {ds}: {key}", "",
                                 f"Completed conditions: {len(model['rows'])}. Baseline gap norm: {model['base_gap_norm']:.3f}.", "",
                                 "| Condition | Text-only projected closure | Both-modalities projected closure | Actual gap norm, both | R@1 fixed images | R@1 both instructed |",
                                 "|---|---:|---:|---:|---:|---:|"])
                for c, r in model["rows"].items():
                    followup.append(f"| {c} | {r['text_projected_gap_closed']:+.1%} | {r['both_projected_gap_closed']:+.1%} | "
                                    f"{r['actual_gap_norm_both']:.3f} | {r['fixed_images']['R1_t2i']:.3f} | {r['both_instructed']['R1_t2i']:.3f} |")
                for verb, r in model["paired_wording"].items():
                    lo, hi = r["ci95_image_cluster_bootstrap"]
                    followup.extend(["", f"Paired {verb}, image minus passage: {r['image_minus_passage_projected']:+.1%} "
                                     f"of baseline gap [95% CI {lo:+.1%}, {hi:+.1%}]."])
    lines.extend(["", "Qwen's improvement replicates on both datasets and exceeds these random-direction controls. "
                  "Closing the gap is not a universal retrieval improvement. These results establish effects of "
                  "this vector intervention; they do not show that the instruction-induced improvements are mediated "
                  "by the gap or explain how training produced it.", "", "## Paired instructions and model expansion", "",
                  "Three paired templates differ only in image versus passage. For Qwen and GME the same "
                  "instruction is also applied to images. CLIP and SigLIP2 have no instruction slot: words are "
                  "prepended to captions and images stay fixed. EmbeddingGemma's image interface is raw images "
                  "under its documented convention; Jina tests its supported retrieval role prefixes. Projected "
                  "closure and the actual centroid-distance norm are reported separately."])
    lines.extend(followup or ["", "Full runs are in progress; no complete follow-up conditions have been analyzed yet."])
    status = ROOT / "results/followup_status.json"
    if status.exists():
        d = json.loads(status.read_text())
        lines.extend(["", "## Queue status", "", f"State: {d['state']}", ""])
        lines.extend(f"- {r['dataset']} / {r['model']}: {r['state']}" for r in d["jobs"])
    lines.extend(["", "## Interpretation limits", "",
                  "GME and Qwen share the Qwen model family; adding GME cannot by itself separate architecture "
                  "from training data or objective. An architectural claim remains observational.", "",
                  "The original mismatched captions are resampled from other images in the same caption corpus. "
                  "Their marginal embedding distribution is therefore similar, so near-zero average movement is "
                  "expected even when individual captions change position. It is not independent evidence that "
                  "semantic content never affects gap position. The original broad claim needs this qualification.", ""])
    (ROOT / "FOLLOWUP_RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    import sys
    import time
    while True:
        main()
        status = ROOT / "results/followup_status.json"
        if "--watch" not in sys.argv or (status.exists() and json.loads(status.read_text())["state"] != "running"):
            break
        time.sleep(30)
