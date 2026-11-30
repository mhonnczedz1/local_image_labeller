"""Chapters 3 to 5: score labelers against a judge's answers.

Reads the labelers' picks ({photo: [labels]}, in order) and the judge's answers ({photo: [labels judged visible]},
one or more result files). For each labeler reports:

  - the share of labels the judge found visible, overall and by position in the photo's list (position 1
    is the strongest label),
  - how many different labels were checked at least twice and how many of those pass 70% of the time,
  - the photo pass rule: 3 or more labels and at least two thirds visible (document like photos are
    counted apart, when a list of them is given),
  - optionally, precision when only the strongest share of labels is kept (needs the score files).

Usage:
  python -m pipeline.score_judged --judged check-result-*.json --picks raw=raw.json zscore=zscore.json
         [--scores raw=raw.scores.json] [--ids check-ids.txt] [--docs doc-photos.txt] [--out summary.md]
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np


def norm(label: str) -> str:
    return " ".join(label.lower().split())


def load_judged(paths: list[Path]) -> dict[str, set[str]]:
    ok: dict[str, set[str]] = {}
    for f in paths:
        for i, v in json.loads(f.read_text()).items():
            ok[i] = {norm(l) for l in v}
    return ok


def score_one(name: str, picks: dict[str, list[str]], ok: dict[str, set[str]], docs: set[str]) -> str:
    total = good = 0
    pos = [[0, 0] for _ in range(5)]
    per_label: dict[str, list[int]] = collections.defaultdict(list)
    everyday = passing = 0
    for i, labels in picks.items():
        if i not in ok:
            continue
        hits = 0
        for r, l in enumerate(labels):
            p = int(norm(l) in ok[i])
            total += 1
            good += p
            hits += p
            if r < 5:
                pos[r][0] += p
                pos[r][1] += 1
            per_label[norm(l)].append(p)
        if i not in docs:
            everyday += 1
            passing += int(len(labels) >= 3 and hits * 3 >= len(labels) * 2)
    multi = [v for v in per_label.values() if len(v) >= 2]
    reliable = sum(1 for v in multi if sum(v) / len(v) >= 0.7)
    by_pos = ", ".join(f"{a / max(b, 1) * 100:.0f}%" for a, b in pos)
    return (
        f"| {name} | {total} | {good / max(total, 1) * 100:.0f}% | {len(per_label)} | {reliable} of {len(multi)} | {by_pos} "
        f"| {passing / max(everyday, 1) * 100:.0f}% of {everyday} |"
    )


def keep_strongest(name: str, picks, scores, ok) -> list[str]:
    rows = [(s, int(norm(l) in ok[i])) for i, ls in picks.items() if i in ok for l, s in zip(ls, scores[i])]
    rows.sort(key=lambda r: -r[0])
    out = [f"{name}: precision when only the strongest share of labels is kept"]
    for share in (1.0, 0.75, 0.5, 0.4, 0.3, 0.2, 0.1):
        keep = rows[: max(1, int(len(rows) * share))]
        photos = len(ok)
        out.append(f"- keep {share * 100:.0f}% of labels ({len(keep) / photos:.1f} per photo): precision {np.mean([k[1] for k in keep]) * 100:.0f}%")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judged", type=Path, nargs="+", required=True)
    ap.add_argument("--picks", nargs="+", required=True, help="name=file.json")
    ap.add_argument("--scores", nargs="*", default=[], help="name=file.json (same order as picks)")
    ap.add_argument("--docs", type=Path, help="text file of photo ids that are document like")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    ok = load_judged(a.judged)
    docs = set(a.docs.read_text().split()) if a.docs else set()
    head = [
        f"{len(ok)} judged photos.", "",
        "| Labeler | Labels checked | Labels judged visible | Different labels | Different labels that pass 70% (2+ checks) | Visible by position 1 to 5 | Everyday photos that pass |",
        "|---|---|---|---|---|---|---|",
    ]
    rows, extra = [], []
    score_files = dict(s.split("=", 1) for s in a.scores)
    for spec in a.picks:
        name, path = spec.split("=", 1)
        picks = json.loads(Path(path).read_text())
        rows.append(score_one(name, picks, ok, docs))
        if name in score_files:
            extra += [""] + keep_strongest(name, picks, json.loads(Path(score_files[name]).read_text()), ok)
    text = "\n".join(head + rows + extra) + "\n"
    print(text)
    if a.out:
        a.out.write_text(text)


if __name__ == "__main__":
    main()
