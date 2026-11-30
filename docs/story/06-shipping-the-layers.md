# 6. Shipping the layers

Training produces hundreds of independent layers. Shipping needs one small file a phone, a CLI or a browser can read, and a model small enough to carry. This chapter covers what happens between "the layers work" and "the labeller is a product".

Code: [`pipeline/export_layers.py`](../../pipeline/export_layers.py), [`labeller/tagger.py`](../../labeller/tagger.py), [`scripts/setup.py`](../../scripts/setup.py). The result: [`model/content_layers.json`](../../model/content_layers.json).

## Merging near duplicates

The yes or no passes produced a long tail of labels that mean the same thing: "selfie" and "taking a selfie", "scooter", "moped", "motorbike" and "motorcycle", "mask" and "face mask", "grave", "gravestone" and "graveyard". Left alone they cause two problems: a photo gets "scooter, moped, motorcycle" as three of its five labels, and each near-duplicate has fewer examples than the combined label would.

[`pipeline/config/label-merge.json`](../../pipeline/config/label-merge.json) has 48 merge groups. The merged label keeps every member layer and fires when any member fires. Its score is its best member's score. So the label "motorcycle" is four layers, and the photo gets one label, not four.

A second list of 19 labels is dropped as too broad to be useful: "outdoor", "indoor", "standing", "light", "weather", "pattern", "eye", "hand" and similar. Several were among the most frequent labels and among the least informative ones.

A third list names the document like labels (receipt, document, screenshot, photo of a screen, QR code, handwritten note, ID card, presentation slide, text, app, computer monitor). A photo where one of them fires gets at most 2 labels, document like ones first. Documents do not need 3 to 5 labels, and the pass rule does not count them.

## One file, no dependencies

Each member is a weight vector, a bias and a cut-off. The standardisation done during training is folded into the weights ([`labeller/layers.py`](../../labeller/layers.py), `folded`), so a member needs only:

```
p = sigmoid( bias + weight . x )          x: the L2 normalised 512 numbers from the picture model
fires when p >= cut
```

`content_layers.json` stores 305 members as base64 float32 (512 numbers each), grouped under 229 labels, plus the document like list and the top-up settings. 0.87 MB in total. The runtime is a matrix multiply and a handful of comparisons, so the same file works in Python and in the browser (the demo) without a machine learning library for this half.

The tagger steps ([`Tagger`](../../labeller/tagger.py)):

1. every member: `p`, fires if `p >= cut`, score `p / cut`,
2. a merged label fires if any member fires and scores as its best member,
3. document like photo: the 2 best fired labels, document like first,
4. otherwise the fired labels by score, topped up to 3 with the best scoring labels whose score is at least 0.3 (that is 30% of their own cut-off), capped at 5.

The top-up floor was 0.5 in the pilot rounds and lowered to 0.3 in the retraining round (chapter 7). The tagger was checked against the reference implementation used during the experiments on 997 phone photos: identical label lists on all 997.

## The picture model

A phone only needs the picture half. The text half exists to compare against text and is not used once the layers replace it. The community ONNX file holds both halves in one 84.7 MB int8 graph. Cutting out the picture half (`onnx.utils.extract_model`, inputs `pixel_values`, output `image_embeds`) gives 39.8 MB, checked to produce the same vectors as the combined file.

| Picture model | File |
|---|---|
| TinyCLIP 39M, picture half, int8 | 39.8 MB |
| TinyCLIP 39M, combined, int8 | 84.7 MB |
| SigLIP 2 base, int8 (the first candidate) | 94.6 MB |

Fewer than half the bytes of SigLIP 2, and no worse at labelling in these tests (chapters 3 to 5).

## What got dropped, and the Documents layer

The first export had 230 trained layers, merged into 145 labels in a 0.66 MB file. After the retraining round (chapter 7) it was 305 layers and 229 labels in 0.87 MB. [`results/export-first.md`](../../results/export-first.md), [`results/export-final.md`](../../results/export-final.md).

The export also carries a Documents layer: one more layer trained on a photo level "is this a document" key (413 photos, 75 of them documents). Scored on the 193 photos the author had reviewed by hand, cross validated over 5 seeds, it gets 81% precision and 89% recall, against 80% and 93% for SigLIP 2 base. This is what allowed SigLIP 2 to leave the app altogether: the model that was good enough for Documents, and the one that was good for content labels, became the same smaller one. The tagger does not read that layer; it exists for a host app that fills a Documents folder.

## Setup, and what is not in the repository

The 40 MB picture model and the 85 MB combined file are not committed. [`scripts/setup.py`](../../scripts/setup.py) downloads the public community ONNX file from huggingface.co, cuts out the picture half, computes the text vectors of the 229 shipped labels (needed only for the base column of the comparison) and copies the demo's files. It is safe to re-run. Public sources only; photos are never uploaded.

Next: [on the phone, and the retraining round](07-the-phone.md).
