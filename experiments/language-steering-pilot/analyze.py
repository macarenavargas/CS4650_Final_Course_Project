"""Transparent pilot proxies. Raw generations must also be inspected manually."""
import collections
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
rows = [json.loads(x) for x in (ROOT / "generations.jsonl").read_text().splitlines()]
groups = collections.defaultdict(list)
for row in rows:
    text = row["output"].lower()
    # Narrow lexicon valid only for this tiny dollar-amount pilot, not a general LID.
    row["spanish_proxy"] = bool(re.search(r"\b(dólares|dólar)\b", text)) and not bool(re.search(r"\b(dollars|did|not)\b", text))
    neg = bool(re.search(r"\b(no|nunca|jamás|not|never|didn't)\b", text))
    row["polarity_proxy"] = neg == row["negative"]
    row["detail_proxy"] = row["digits_preserved"] and row["polarity_proxy"]
    row["name_preserved"] = bool(re.search(r"\b"+re.escape(row["subject"].lower())+r"\b", text))
    groups[row["condition"]].append(row)
summary = {}
for name, rs in groups.items():
    spanish = [r for r in rs if r["spanish_proxy"]]
    summary[name] = dict(n=len(rs), spanish_proxy=sum(r["spanish_proxy"] for r in rs),
                         digits_preserved=sum(r["digits_preserved"] for r in rs),
                         polarity_proxy=sum(r["polarity_proxy"] for r in rs),
                         details_proxy=sum(r["detail_proxy"] for r in rs),
                         name_preserved=sum(r["name_preserved"] for r in rs),
                         spanish_and_details_proxy=sum(r["detail_proxy"] for r in spanish),
                         hit_token_cap=sum(r["generated_tokens"]==40 for r in rs),
                         seconds=sum(r["seconds"] for r in rs))
(ROOT / "summary.json").write_text(json.dumps(summary, indent=2))
(ROOT / "scored_generations.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows))
print("Condition | n | Spanish proxy | digits | polarity | both details | Spanish+details | cap")
for name, s in summary.items():
    print(name, *[s[k] for k in ["n", "spanish_proxy", "digits_preserved", "polarity_proxy", "details_proxy", "spanish_and_details_proxy", "hit_token_cap"]], sep=" | ")
print("Generation seconds:", round(sum(r["seconds"] for r in rows), 1))
