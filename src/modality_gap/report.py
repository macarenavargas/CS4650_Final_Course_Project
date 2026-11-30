"""Write the current two-model report from cached analyses; no model inference."""
from datetime import datetime, timezone
import json
from .common import ROOT
from .models import MODELS


def pp(x):
    return f"{x*100:+.1f}"


def paper_section():
    """Summaries of paper_analysis.json (centering, sweep regression, gap diagnostics)."""
    lines = ['', '## Paper analyses', '',
             '400-image galleries; paired image-cluster bootstrap 95% CIs (2,000 draws). Centering subtracts '
             'each modality\'s own gallery mean (transductive). Gains are text-to-image R@1 changes in pp '
             'relative to the base condition under the same treatment (raw or centered).']
    for ds in ('coco', 'flickr'):
        res = ROOT/'results' if ds == 'coco' else ROOT/'results'/ds
        p = res/'paper_analysis.json'
        if not p.exists():
            continue
        models = json.loads(p.read_text())
        for key in MODELS:
            if key not in models:
                continue
            m = models[key]
            lines.extend(['', f'### {ds}: {key}', '',
                          f"Base R@1 raw {m['followup_text_centering']['base_R1_raw']:.3f}, "
                          f"centered {m['followup_text_centering']['base_R1_centered']:.3f}.", '',
                          '| Condition | Instructed side | Gain raw (pp) [CI] | Gain centered (pp) [CI] | Removed by centering (pp) [CI] |',
                          '|---|---|---|---|---|'])
            for block, side in (('followup_text_centering', 'text'), ('followup_both_centering', 'both')):
                for c, r in m[block]['rows'].items():
                    f = lambda k: f"{pp(r[k])} [{pp(r[k+'_ci95'][0])}, {pp(r[k+'_ci95'][1])}]"
                    lines.append(f"| {c} | {side} | {f('gain_raw')} | {f('gain_centered')} | "
                                 f"{pp(r['gain_removed_by_centering'])} [{pp(r['gain_removed_ci95'][0])}, {pp(r['gain_removed_ci95'][1])}] |")
            reg = m['sweep_regression']
            lines.extend(['', f"Instruction sweep (n={reg['n_conditions']} conditions, descriptive): "
                          f"Spearman(projected closure, dR@1) {reg['spearman_closed_vs_dR1'][0]:+.2f}; "
                          f"Pearson(d matched cos, dR@1) {reg['pearson_dcos_vs_dR1'][0]:+.2f}; "
                          f"partial Pearson(closure, dR@1 | d matched cos) {reg['partial_pearson_closed_vs_dR1_given_dcos'][0]:+.2f}."])
            d = m['gap_diagnostics']
            curve = ', '.join(f"{a}: {v:.3f}" for a, v in d['R1_t2i_by_alpha_prior_form'].items())
            lines.extend(['', 'Gap shift as an image prior b_i = g.i (exact for text-to-image ranking): '
                          f"b favours the correct image over the strongest wrong one in "
                          f"{d['frac_failures_prior_favours_correct']:.0%} of {d['failures']} base failures and favours the wrong "
                          f"image in {d['frac_successes_prior_favours_wrong']:.0%} of successes. "
                          f"Spearman(b, hubness) {d['spearman_prior_vs_hubness']:+.2f}. "
                          f"Variance share along g: text {d['text_variance_share_along_gap']:.4f}, "
                          f"images {d['image_variance_share_along_gap']:.4f} (uniform {d['uniform_share']:.4f}).",
                          '', f"Full-gallery R@1 by alpha: {curve}."])
    return lines


def main():
    lines = ['# Modality gap: Qwen3-VL and EmbeddingGemma 2', '',
             f'Updated: {datetime.now(timezone.utc).isoformat()}', '',
             'Active scope: two models, COCO and Flickr30k. This report reads saved analyses only.', '',
             '## Held-out gap-vector intervention', '',
             'The correction is estimated on the other image fold. Each evaluation gallery has 200 images '
             'and 1,000 captions; alpha=1 adds one training-fold gap vector before normalization. '
             'Intervals resample images with their captions (2,000 draws), conditional on the fixed split/gallery. '
             'Ten random directions are orthogonal to the gap and matched in length before normalization.', '',
             '| Dataset | Model | Base R@1 | Shifted R@1 | Change (pp), 95% CI | Random change range (pp) |',
             '|---|---|---:|---:|---|---|']
    followup = []
    for ds in ('coco', 'flickr'):
        res = ROOT/'results' if ds=='coco' else ROOT/'results'/ds
        p = res/'intervention.json'
        if p.exists():
            models = json.loads(p.read_text())['models']
            for key in MODELS:
                if key not in models:
                    continue
                rows = models[key]
                a = rows['gap:1']; lo, hi = a['delta_t2i_ci95']
                controls = [rows[f'orthogonal_{j}:1']['delta_t2i']*100 for j in range(10)]
                lines.append(f"| {ds} | {key} | {rows['gap:0']['R1_t2i']:.3f} | {a['R1_t2i']:.3f} | "
                             f"{a['delta_t2i']*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}] | {min(controls):+.2f} to {max(controls):+.2f} |")
        p = res/'followup_analysis.json'
        if p.exists():
            models = json.loads(p.read_text())
            for key in MODELS:
                if key not in models:
                    continue
                model = models[key]
                followup.extend(['', f'### {ds}: {key}', '',
                                 f"Completed conditions: {len(model['rows'])}. Baseline gap norm: {model['base_gap_norm']:.3f}.", '',
                                 '| Condition | Text projected closure | Both projected closure | Actual gap norm, both | R@1 fixed images | R@1 both instructed |',
                                 '|---|---:|---:|---:|---:|---:|'])
                for condition, row in model['rows'].items():
                    followup.append(f"| {condition} | {row['text_projected_gap_closed']:+.1%} | {row['both_projected_gap_closed']:+.1%} | "
                                    f"{row['actual_gap_norm_both']:.3f} | {row['fixed_images']['R1_t2i']:.3f} | {row['both_instructed']['R1_t2i']:.3f} |")
                for verb, row in model['paired_wording'].items():
                    lo, hi = row['ci95_image_cluster_bootstrap']
                    followup.extend(['', f"Paired {verb}, image minus passage: {row['image_minus_passage_projected']:+.1%} "
                                     f'of baseline gap [95% CI {lo:+.1%}, {hi:+.1%}].'])
    lines.extend(paper_section())
    lines.extend(['', '## Instructions and formatting', '',
                  'These tables use the original 400-image galleries. They should not be compared directly '
                  'with absolute held-out intervention accuracies above. Qwen supports instructions on text '
                  'and images; EmbeddingGemma uses supported text prefixes and fixed raw-image embeddings. '
                  'Projected closure is measured along the original gap; it is not actual distance reduction.'])
    lines.extend(followup)
    status = ROOT/'results/followup_status.json'
    if status.exists():
        d = json.loads(status.read_text())
        lines.extend(['', '## Execution status', '', f"State: {d['state']}", ''])
        lines.extend(f"- {r['dataset']} / {r['model']}: {r['state']}" for r in d['jobs'] if r['model'] in MODELS)
    lines.extend(['', '## Interpretation limits', '',
                  'The same vector intervention helps Qwen and harms EmbeddingGemma in these saved tests. '
                  'This does not establish mediation of instruction effects or isolate architecture from '
                  'training, size, or input interface.', '',
                  'Mismatched captions come from the same corpus and have similar marginal distributions; '
                  'near-zero mean displacement does not establish content independence. '
                  'The gap and centroid shifts are established techniques; see the research plan for prior work.', ''])
    out = ROOT/'reports/RESULTS.txt'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines))
    print(out)


if __name__ == '__main__':
    main()
