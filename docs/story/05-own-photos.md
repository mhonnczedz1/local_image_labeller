# 5. Training on the photos that matter

The yes or no key fixed the count on public stock photos. The product is not stock photos. It is a phone library: selfies, receipts, people at tables, scooters, school papers, screenshots. Would layers trained on stock photos work on those?

## They did not

Layers trained on 600 public photos with the yes or no key, run on 100 phone photos the layers had never seen (the "pilot"), judged blind by a different model than the one that wrote the key:

| Layers trained on | Labels per photo | Photos with 3+ | Photos with no label | Labels visible | Everyday photos passing the rule |
|---|---|---|---|---|---|
| 600 public photos | 1.4 | 18% | 29% | 67% of 142 | 17% |

Stock photography and phone snapshots differ in subjects, composition and which labels matter. That is the likely reading (the gap itself is measured, the cause was not separately tested). Public photos had been a way to find labels with 30 examples. They could not stand in for the library the labeller had to work on.

## Why the base model needed adapting

TinyCLIP learned from YFCC15M, a 15 million image subset of Flickr photos (the model's name says so). Photos that people choose to share online tend to be composed, in focus and reasonably lit, and stock photos, the public set used here, are more polished still. A phone library looks different: low light, motion blur, cluttered indoor scenes, half-framed subjects, selfies, screenshots, receipts and papers, and many near-identical shots.

The working hypothesis is that the base model's general features are good, but that what separates "cat" from "not cat" in clean web photos is not quite what separates them in a messy phone library. The decision boundaries learned on one do not hold on the other. That is a domain gap, and it is why the model needed adapting to this library at all.

What the numbers support:

- The same recipe gave 17% of everyday photos passing when the layers were trained on public photos, and 68% to 74% when trained on phone photos. Only the training photos changed.
- Public-photo layers left 29% of phone photos with no label at all.

What was not measured, so it stays a hypothesis:

- The blind-judged zero-shot tests (chapter 3) used public photos only. Zero-shot on phone photos was only compared with a noisy reference, so there is no like-for-like "clean photos against messy photos" number for the base model.
- Whether the gap comes from image quality or from subject matter (people and paperwork against landscapes and objects) was not separated.

This is the reason a linear probe fits the job. It adapts the model to a particular library cheaply: it re-weights the features the model already produces towards what this library's labels look like, without touching the 40 MB model. The adaptation data has to look like the library it will serve.

## Training on the author's own photos

The same pipeline, with the phone photos as the key. About 30 candidate labels per photo were proposed (12 phone-photo phrases, 12 by z-score against the library, 6 best raw matches, [`pipeline/make_candidates.py`](../../pipeline/make_candidates.py)), and a small cloud model answered yes or no for each. An average photo got 5.3 clearly visible labels. Thumbnails only, 50 photos per batch, one image read at a time.

| Round | Labels with a cut-off | Labels per photo | Photos with 3+ | Labels visible | Everyday photos passing |
|---|---|---|---|---|---|
| 600 public photos | 107 | 1.4 | 18% | 67% of 142 | 17% |
| 900 own photos | 91 | 3.7 | 66% | 88% of 372 | 68% |
| 900 own + 600 public | 204 | 4.1 | 72% | 88% of 414 | 74% |
| 1,399 own | 137 | 4.2 | 72% | 87% of 416 | 72% |
| 1,399 own + 600 public | 249 | 4.2 | 70% | 88% of 424 | 73% |

Same 100 pilot photos throughout, never trained on. 78 of them are everyday photos (the other 22 are document like), so each percentage in the last column moves in steps of about 1.3 points and carries an error bar near 9 points.

Two things stand out. First, own photos alone moved the pass rate from 17% to 68% to 74%, with labels judged visible at 87% to 88%: the quality bar (70%) was met comfortably from the start. Second, going from 900 to 1,399 photos did almost nothing for the pass rate even though it added 46 labels. So the limiting factor had moved, and the 72% to 73% ceiling had a cause. [`results/stock-layers-on-own-photos.md`](../../results/stock-layers-on-own-photos.md), [`own-photo-layers-900.md`](../../results/own-photo-layers-900.md), [`own-photo-layers-1399.md`](../../results/own-photo-layers-1399.md).

## The ceiling was a count problem, not a quality problem

Looking at the photos that failed the rule in the 1,399 round: 19 or 20 of the 78 failed because they had fewer than 3 labels. Only 1 to 3 failed because a label was wrong (88% of labels were visible). The layers were doing their job, being right when they spoke. They were just quiet: a cut-off tuned for 70% precision leaves many photos with only one or two labels.

The fix is not a bigger model or more data. It is a rule at the end:

> Every everyday photo gets at least 3 labels. If fewer than 3 labels pass their cut-off, add the best scoring labels from below their cut-offs, as long as they reach a floor (a fraction of their own cut-off).

The floor is what keeps the rule honest: the added labels are near misses, not noise. With a floor of half the cut-off:

| Variant | Labels per photo | Photos with 3+ | Labels visible | Everyday photos passing |
|---|---|---|---|---|
| Without the rule, own | 4.2 | 72% | 87% of 416 | 72% |
| With the rule, own | 4.4 | 86% | 85% of 440 | 78% |
| Without the rule, own + public | 4.2 | 70% | 88% of 424 | 73% |
| With the rule, own + public | 4.5 | 85% | 86% of 453 | 81% |

The count bar (85% of photos with 3 or more) was reached, the share of labels judged visible dipped about 2 points (the topped-up labels were nearly as often right as the rest), and the pass rate rose by 6 to 8 points. Pilot of 78 photos, so plus or minus 9 points: close to the 85% pass rate target, not conclusively past it. The rule is implemented in [`labeller/tagger.py`](../../labeller/tagger.py) (`Tagger.tag`, step 4) and applied to vectors by [`pipeline/tag_photos.py`](../../pipeline/tag_photos.py); `--min-labels 0` switches it off for the "without" rows. [`results/top-up-rule.md`](../../results/top-up-rule.md).

## The fresh test

By now many choices had been tuned on those 100 pilot photos: which mix of data, which floor, which rule. So the last check used photos that played no part in any of it: 120 new photos pulled from the phone after all training and tuning, labelled by the layers (1,399 own plus 600 public photos, with the top-up rule), and judged blind.

| | |
|---|---|
| Labels per photo | 4.7 |
| Photos with 3 or more labels | 88% |
| Labels judged visible | 86% of 566 |
| Everyday photos passing the rule | 83% of 95 (25 document like photos left out) |

The count bar (85%) was met within noise and the quality bar (70%) with a wide margin. The estimate held on photos nobody had seen, which is the number to trust over the pilot's. [`results/fresh-test.md`](../../results/fresh-test.md).

## What this chapter changed

- The training set that matters is the one that looks like the product. Public photos found labels; they did not teach the product's distribution.
- When a layer is right when it speaks, the shortfall is silence. A cut-off tuned for precision is tuned against count. The top-up rule trades a little precision for count only for photos that need it.
- Judge on photos you never touched. The pilot said 81%, the fresh test said 83%, close enough to believe; a gap would have meant tuning to the test.

Next: [packaging it: merging, exporting and the model file](06-shipping-the-layers.md).
