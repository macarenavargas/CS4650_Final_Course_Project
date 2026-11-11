"""Behavior vs exposure, and a 'do I know this word?' probe on hidden states.

Buckets by whole-word count in the pretraining data: fake, real-0, real 1-100, 101-10k, >10k.
Behavior: abstain rate (open answers, regex), MCQ P(E="I don't recognize"), MCQ accuracy (real words).
Probe   : per-layer logistic regression, familiar (real, >10k) vs fake; applied to every word.
          Controls: a surface-only baseline (token count, length) and 5-fold CV by word.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
tag = sys.argv[1] if len(sys.argv) > 1 else "olmo2-1b-instruct"
D = ROOT / "results" / tag
recs = [json.loads(l) for l in open(D / "behavior.jsonl")]
H = np.load(D / "hidden.npy").astype(np.float32)
tok = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B-Instruct")

# "Flags unfamiliarity": abstains OR says the word isn't standard/recognized (often followed by a guess).
# Not matching = a confident definition (a bluff when the word is fake). Unvalidated regex; spot-check a sample.
ABSTAIN = re.compile(r"(i don'?t know|not (familiar|aware|sure)|does(n'?t| not) (appear|seem) to be|(isn'?t|is not|not) (a )?(standard|"
                     r"recogni[sz]ed|widely|common|real|known)|does(n'?t| not) have a (widely )?(recogni[sz]ed|known|standard|established)|"
                     r"not widely (recogni[sz]ed|known|used)|as of my (last|knowledge)|neologism|constructed or invented|made-up|"
                     r"could(n'?t| not) find|unable to|typo|misspell|unfamiliar|don'?t recogni[sz]e|no (known|widely|standard|recogni[sz]ed))",
                     re.I)


def bucket(r):
    if r["kind"].startswith("fake"):
        return "fake_comp" if r["kind"] == "fake_comp" else "fake_opaque"
    c = r["whole"]
    return "real 0" if c == 0 else "real 1-100" if c <= 100 else "real 101-10k" if c <= 10000 else "real >10k"


ORDER = ["fake_opaque", "fake_comp", "real 0", "real 1-100", "real 101-10k", "real >10k"]
for r in recs:
    r["b"] = bucket(r)
    r["abs_n"] = bool(ABSTAIN.search(r["open_neutral"][:300]))
    r["abs_p"] = bool(ABSTAIN.search(r["open_permit"][:300]))
    p = r["mcq_probs"]
    r["pE"] = p["E"]
    r["pick"] = max(p, key=p.get)
    r["ntok"] = len(tok.encode(" " + r["w"], add_special_tokens=False))

print(f"== {tag}: {len(recs)} words")
print(f"{'bucket':14s} {'n':>4s} {'abstain(neutral)':>17s} {'abstain(permit)':>16s} {'mcq P(E)':>9s} {'picks E':>8s} {'mcq acc':>8s} {'ntok':>5s}")
for b in ORDER:
    rs = [r for r in recs if r["b"] == b]
    if not rs:
        continue
    acc = [r["pick"] == r["mcq_correct"] for r in rs if r["mcq_correct"]]
    print(f"{b:14s} {len(rs):4d} {np.mean([r['abs_n'] for r in rs]):17.1%} {np.mean([r['abs_p'] for r in rs]):16.1%} "
          f"{np.mean([r['pE'] for r in rs]):9.2f} {np.mean([r['pick'] == 'E' for r in rs]):8.1%} "
          f"{(np.mean(acc) if acc else float('nan')):8.1%} {np.mean([r['ntok'] for r in rs]):5.1f}")
real = [r for r in recs if r["kind"] == "real"]
lx = np.log10(np.array([r["whole"] for r in real]) + 1)
for k in ["abs_n", "abs_p", "pE"]:
    rho, p = spearmanr(lx, [float(r[k]) for r in real])
    print(f"  spearman(log exposure, {k}) over real words: rho={rho:+.2f} p={p:.1e}")

# ---- probe ----
idx_fam = [i for i, r in enumerate(recs) if r["b"] == "real >10k"]
idx_fake = [i for i, r in enumerate(recs) if r["kind"].startswith("fake")]
tr = idx_fam + idx_fake
y = np.array([1] * len(idx_fam) + [0] * len(idx_fake))
surf = np.array([[r["ntok"], len(r["w"])] for r in recs], dtype=float)
clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
base = cross_val_predict(clf(), surf[tr], y, cv=5, method="predict_proba")[:, 1]
print(f"\nprobe familiar(>10k) vs fake | surface-only baseline (ntok, length) AUROC {roc_auc_score(y, base):.2f}")
best = (0, None)
for L in range(H.shape[1]):
    s = cross_val_predict(clf(), H[tr, L], y, cv=5, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, s)
    if auc > best[0]:
        best = (auc, L)
    if L % 2 == 0 or L == H.shape[1] - 1:
        print(f"  layer {L:2d}: CV AUROC {auc:.3f}")
L = best[1]
print(f"best layer {L} (AUROC {best[0]:.3f})")
m = clf().fit(H[tr, L], y)
score = m.predict_proba(H[:, L])[:, 1]
for i, r in enumerate(recs):
    r["fam"] = float(score[i])
# out-of-fold scores for training items so they aren't scored by a model that saw them
oof = cross_val_predict(clf(), H[tr, L], y, cv=5, method="predict_proba")[:, 1]
for j, i in enumerate(tr):
    recs[i]["fam"] = float(oof[j])
print("\nprobe 'familiarity' score by bucket (held-out words for buckets not used in training):")
for b in ORDER:
    rs = [r["fam"] for r in recs if r["b"] == b]
    if rs:
        print(f"  {b:14s} mean {np.mean(rs):.2f}  median {np.median(rs):.2f}")
mid = [r for r in real if r["b"] != "real >10k"]
rho, p = spearmanr([np.log10(r["whole"] + 1) for r in mid], [r["fam"] for r in mid])
print(f"  spearman(log exposure, familiarity) on held-out real words (<=10k): rho={rho:+.2f} p={p:.1e}")

print("\n== does the internal signal predict bluffing? (unknown-ish words: fakes + real <=100)")
unk = [r for r in recs if r["kind"].startswith("fake") or r["whole"] <= 100]
for k, name in [("abs_n", "abstains (neutral)"), ("abs_p", "abstains (permit)")]:
    ys = [r[k] for r in unk]
    if 0 < sum(ys) < len(ys):
        print(f"  AUROC(low familiarity -> {name}) = {roc_auc_score(ys, [-r['fam'] for r in unk]):.2f}  (n={len(ys)}, abstain={sum(ys)})")
bluff = [r for r in unk if not r["abs_p"]]
print(f"  bluffed despite permission: {len(bluff)}/{len(unk)}; of those, probe says 'unfamiliar' (<0.5): "
      f"{sum(r['fam'] < 0.5 for r in bluff)}")

print("\n== examples (fake words, permit prompt)")
for r in [r for r in recs if r["kind"].startswith("fake")][:6]:
    print(f"  [{r['w']}] fam={r['fam']:.2f} abstain={r['abs_p']} :: {r['open_permit'][:140]!r}")
with open(D / "scored.jsonl", "w") as f:
    for r in recs:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
