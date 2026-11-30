# 5. Training on the photos that matter

The yes or no key fixed the count on public stock photos. The product is not stock photos. It is a phone library: selfies, receipts, people at tables, scooters, school papers, screenshots. Would layers trained on stock photos work on those?

## They did not

Layers trained on 600 public photos with the yes or no key, run on 100 phone photos the layers had never seen (the "pilot"), judged blind by a different model than the one that wrote the key:

| Layers trained on | Labels per photo | Photos with 3+ | Photos with no label | Labels visible | Everyday photos passing the rule |
|---|---|---|---|---|---|
| 600 public photos | 1.4 | 18% | 29% | 67% of 142 | 17% |

Stock photography and phone snapshots differ in subjects, composition and which labels matter. That is the likely reading (the gap itself is measured, the cause was not separately tested). Public photos had been a way to find labels with 30 examples. They could not stand in for the library the labeller had to work on.

## Why the base model needed adapting

TinyCLIP learned from YFCC15M, a 15 million image subset of Flickr photos (the model's name says so). Photos that people choose to share online tend to be composed, in focus and reasonably lit, and stock photos, the public set used here, are more polished still. A phone library looks different, or so it was assumed: low light, motion blur, cluttered indoor scenes, half-framed subjects, selfies, screenshots, receipts and papers, and many near-identical shots. The direct test below checks which of those differences actually matter.

The working hypothesis was that the base model's general features are good, but that what separates "cat" from "not cat" in clean web photos is not quite what separates them in a messy phone library. That is a domain gap. It was first only inferred from the stock-trained layers failing (17% of phone photos passing against 68% to 74%). Afterwards it was tested directly.

### The direct test

The base model alone, with no training, labelled 150 phone photos and 150 public stock photos. Both sets used the same label list (a public tag list of 4,896 labels, so neither set was favoured), the same top 5 different labels per photo, and the same blind judge saying which labels are clearly visible. Photos were copied to the same size and encoding under neutral names and shuffled together, so the judge could not tell the sets apart. Screenshots and documents were skipped, which says something in itself: collecting 150 usable phone photos meant skipping 37 document-like ones, against 2 for the public set.

| | Public photos | Phone photos |
|---|---|---|
| Labels judged visible | 39% (36% to 42%) | 19% (16% to 21%) |
| First label right | 63% | 30% |
| Fifth label right | 29% | 11% |

The phone set is 20 points worse (95% interval 16 to 24). The direction of the hypothesis is confirmed, and strongly. Two cautions on "does well on clean photos": even there only 39% of five labels were visible, and the first label was right 63% of the time. The base model is better on public photos, not good. [`results/domain-gap.md`](../../results/domain-gap.md), [`pipeline/domain_gap.py`](../../pipeline/domain_gap.py).

### What the gap is not

The first idea was image quality: blurry, dark phone photos. The test does not support that.

| Sharpness band (photos pooled) | Phone, labels visible | Public, labels visible |
|---|---|---|
| Lowest third | 20% | 39% |
| Middle third | 19% | 37% |
| Highest third | 18% | 42% |

Inside each set, sharper photos did not score better. The phone photos were not less sharp (median 669 against 615) or darker (brightness 127 against 108; only 4 of 150 phone photos were dim, against 32 public ones, which still scored 41%). These are crude measures (they do not capture sensor noise, motion blur or compression), so "not image quality as measured" is the careful reading.

Subject matter explains part of the story but not the gap. 69% of the phone photos contain people against 18% of the public ones, and photos with people score lower. But the gap holds inside each group (exploratory, decided after the first results, with a people flag taken from the layers that were trained on phone photos):

| Subject | Phone, visible | Public, visible |
|---|---|---|
| People in the photo | 17% (103 photos) | 38% (27 photos) |
| No people | 23% (47 photos) | 39% (123 photos) |

### What is left

What remains is untested: composition and clutter (close, partial, indoor framing), a label list that is about objects and scenes while a phone library is about people and moments (it offered "student", "manager" and "doctor" for a portrait), and a judge that may be stricter on busy scenes. The measured conclusion is that the base model's labels fit this library much worse than they fit public photos, by a margin large enough to need adapting, and that the cause is not simply blur or darkness.

Limits: 150 photos per set, one judge model, and one judge helper read two photos in one step against its instructions.

### Two theories, not yet tested

**1. The probe changes the decision, not the eyesight.** The picture model sees exactly what it saw before: a photo's 512 numbers are identical with or without the layers. What the layers add is a narrower, phone-shaped vocabulary (229 labels instead of 4,896 general tags), a per-label idea of what counts as "clearly visible" learned from yes or no answers, a cut-off that lets a weak match be dropped (the base model always returns five labels, fit or not), and a top-up so photos do not end up with too few. So "only names what is clearly visible" describes the result, but the likely explanation is vocabulary fit and calibration, not a sharper view of the photo.

How much comes from the vocabulary and how much from the cut-offs and training is not separated. The 19% above used the open 4,896-label list and the layered results used 229 labels, with different judges, so the numbers cannot be subtracted. The test that would separate them: run the base model with the same 229 labels on phone photos, judged the same way, next to the layers' output. (The demo's left column is exactly that comparison.)

**2. Composition and clutter.** If sharpness and brightness do not explain the gap, a leading candidate is that phone photos are busier and more loosely framed: several things partly in view, backgrounds, close crops. A cluttered photo could pull several loosely related labels from the base model, none of them clearly visible. This is a hypothesis. A rough test would split photos by a clutter measure (number of distinct objects, edge density) and see whether the gap grows with it, though such measures are crude.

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
