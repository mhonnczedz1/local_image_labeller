"""The runtime tagger: from one picture vector to a final list of labels.

This is the logic that ships. The browser demo implements exactly the same steps (demo/tagger.js) and a test
checks that both give the same labels. For one L2 normalised picture vector x (512 numbers):

  1. every layer ("member"): p = sigmoid(bias + weight . x). It fires when p >= cut. Its score is p / cut,
     so 1.0 means "exactly at the cut-off".
  2. a label can have several members (near duplicates merged, for example "scooter", "moped" and "motorbike"
     into "motorcycle"). A merged label fires when any member fires, and its score is its best member's.
  3. a photo is document like when a fired label is in `docLike` (receipt, screenshot, qr code...). It gets
     the 2 best fired labels, document like ones first.
  4. otherwise: the fired labels by score, then topped up to `minLabels` with the best scoring labels whose
     score is at least `floor` (just below their cut-off), at most `maxLabels` in all.

The top-up in step 4 is chapter 5: without it, about one everyday photo in four or five came back with fewer
than three labels, and the labels added by the top-up were judged visible almost as often as the rest.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .layers import decode, sigmoid

DEFAULTS = {"minLabels": 3, "maxLabels": 5, "floor": 0.3, "docLike": []}


@dataclass
class Tag:
    label: str
    p: float  # probability of the label's best member
    cut: float  # that member's cut-off
    score: float  # p / cut
    fired: bool  # the label's layer passed its cut-off on its own (False: added by the top-up)


class Tagger:
    def __init__(self, asset: dict) -> None:
        self.a = {**DEFAULTS, **{k: v for k, v in asset.items() if k in DEFAULTS}}
        self.members = asset["members"]
        self.W = np.stack([decode(m["weight"]) for m in self.members]).astype(np.float64)
        self.b = np.array([m["bias"] for m in self.members], dtype=np.float64)
        self.cut = np.array([m["cut"] for m in self.members], dtype=np.float64)
        self.label = [m.get("label", m["name"]) for m in self.members]
        self.doc_like = set(self.a["docLike"])
        self.documents = asset.get("documents")

    @classmethod
    def load(cls, path: str | Path) -> "Tagger":
        return cls(json.loads(Path(path).read_text()))

    def detail(self, x: np.ndarray) -> list[Tag]:
        """Every label with its best member's probability and score, best first."""
        p = sigmoid(self.W @ x + self.b)
        best: dict[str, Tag] = {}
        fired: set[str] = set()
        for lab, pp, c in zip(self.label, p, self.cut):
            s = float(pp / c)
            if lab not in best or s > best[lab].score:
                best[lab] = Tag(lab, float(pp), float(c), s, False)
            if pp >= c:
                fired.add(lab)
        for lab in fired:
            best[lab].fired = True
        return sorted(best.values(), key=lambda t: -t.score)

    def tag(self, x: np.ndarray) -> list[Tag]:
        ranked = self.detail(x)
        fired = [t for t in ranked if t.fired]
        if any(t.label in self.doc_like for t in fired):
            fired.sort(key=lambda t: (t.label not in self.doc_like, -t.score))
            return fired[:2]
        out = list(fired)
        for t in ranked:
            if len(out) >= self.a["minLabels"]:
                break
            if not t.fired and t.score >= self.a["floor"]:
                out.append(t)
        return out[: self.a["maxLabels"]]

    def tags(self, x: np.ndarray) -> list[str]:
        return [t.label for t in self.tag(x)]
