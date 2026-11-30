"""The tagger rules on hand-made layers: merge, document cap, top-up, maximum."""
import numpy as np
import pytest

from labeller.layers import encode
from labeller.tagger import Tagger


def asset(members, **kw):
    out = []
    for name, label, axis, cut in members:
        w = np.zeros(512, dtype=np.float32)
        w[axis] = 10.0  # p = sigmoid(10 * x[axis] - 5): about 0.5 when x[axis] is 0.5
        out.append({"name": name, "label": label, "cut": cut, "bias": -5.0, "weight": encode(w)})
    return {"members": out, **kw}


def vec(**axes):
    x = np.zeros(512)
    for k, v in axes.items():
        x[int(k[1:])] = v
    return x


def test_merged_label_fires_when_any_member_fires():
    t = Tagger(asset([("scooter", "motorcycle", 0, 0.9), ("moped", "motorcycle", 1, 0.9)]))
    assert t.tags(vec(a0=0.0, a1=1.0)) == ["motorcycle"]  # the second member fires on its own


def test_documents_get_at_most_two_labels_with_document_like_first():
    t = Tagger(asset([("a", "park", 0, 0.9), ("b", "receipt", 1, 0.9), ("c", "sea", 2, 0.9)], docLike=["receipt"]))
    out = t.tags(vec(a0=1.0, a1=1.0, a2=1.0))
    assert out[0] == "receipt" and len(out) == 2


def test_top_up_adds_labels_just_below_their_cut_off():
    members = [("a", "one", 0, 0.9), ("b", "two", 1, 0.9), ("c", "three", 2, 0.9), ("d", "far", 3, 0.9)]
    x = vec(a0=1.0, a1=0.55, a2=0.5, a3=0.0)  # only "one" fires; "two" and "three" sit just under their cut
    assert Tagger(asset(members, minLabels=0)).tags(x) == ["one"]
    out = Tagger(asset(members, minLabels=3, floor=0.3)).tags(x)
    assert out[0] == "one" and set(out) == {"one", "two", "three"}  # "far" is below the floor


def test_never_more_than_max_labels():
    members = [(f"l{i}", f"label {i}", i, 0.5) for i in range(8)]
    x = vec(**{f"a{i}": 1.0 for i in range(8)})
    assert len(Tagger(asset(members, maxLabels=5)).tags(x)) == 5


def test_detail_reports_fired_flags():
    t = Tagger(asset([("a", "one", 0, 0.9), ("b", "two", 1, 0.9)]))
    d = {x.label: x for x in t.detail(vec(a0=1.0, a1=0.0))}
    assert d["one"].fired and not d["two"].fired
