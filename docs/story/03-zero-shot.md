# 3. What zero-shot can do

The cheapest labeler is no training at all. CLIP style models put a photo and a piece of text in the same 512 dimensional space, so you can ask how well "a photo of a motorcycle" matches a picture by taking a dot product. Rank a list of labels that way and keep the best few. That is zero-shot labelling, and it was the first thing tried.

```
photo --(picture half, once)--> 512 numbers
"a photo of X" --(text half)--> 512 numbers      for every label X
score(X) = photo . text(X)       keep the top few
```

Code: [`labeller/clip.py`](../../labeller/clip.py), [`labeller/zero_shot.py`](../../labeller/zero_shot.py), [`pipeline/zero_shot.py`](../../pipeline/zero_shot.py).

## Round 1: five models, one word list

413 photos from a phone library, a list of 221 phrases (what phone photos actually show: poses, clothing, settings, small objects, kinds of documents), and five picture models. The reference was a cloud vision model that picked 3 to 5 phrases for each photo (1 or 2 for documents and screenshots).

| Model | File | Precision at 3 | Precision at 5 | Recall at 5 |
|---|---|---|---|---|
| SigLIP 2 base int8 | 95 MB | 28% | 22% | 46% |
| TinyCLIP 8M int8 | 8 MB | 31% | 24% | 49% |
| TinyCLIP 39M int8 | 39 MB | 34% | 26% | 53% |
| TinyCLIP 40M (LAION) int8 | 40 MB | 31% | 23% | 48% |
| OpenAI CLIP B/32 int8 | 87 MB | 29% | 23% | 47% |

Nothing was close to 70%. Two honest caveats make these numbers lower bounds: a correct label that the reference did not pick counts as wrong, and the reference and a person agreed on only 40% of words on the photos the person labelled. Even so, the gap to the bar was too large to explain by noise, and the models were bunched together: a model less than half the size of SigLIP 2 did slightly better.

Full table, including a person's own labels on 65 photos: [`results/zero-shot-five-models.md`](../../results/zero-shot-five-models.md).

## Round 2: how many different labels can it name?

The target needs a large vocabulary, not 221 phrases. The next question was capacity: with a list of 5,081 labels (two public tag lists, one of everyday objects and one of actions, plus 185 added phrases for things phone photos contain), can zero-shot TinyCLIP 39M name different labels for different photos?

It can. On 2,998 public stock photos, picking 5 truly different labels per photo (near duplicates skipped) used 2,539 different labels with the raw cosine and 3,347 with a z-score that compares each label's match with how that label scores on all photos. More than a thousand different labels is easy. [`results/zero-shot-capacity.md`](../../results/zero-shot-capacity.md).

Naming is not the same as naming correctly. A cloud judge looked at 300 of those photos with the 1,500 labels TinyCLIP chose and kept the ones clearly visible:

| Scoring | Labels visible | By position 1, 2, 3, 4, 5 | Different labels that pass 70% (checked 2+ times) |
|---|---|---|---|
| Raw cosine | 44% | 75%, 47%, 40%, 33%, 26% | 117 of 331 |
| Z-score | 32% | 60%, 35%, 29%, 18%, 19% | 67 of 305 |

The first label is right three times out of four. By the fifth it is one in four. A ranked list is not a calibrated list: the model always returns its five best matches, whether or not those matches are any good.

Keeping only the strongest matches helps precision and kills the count:

| Share of labels kept | Labels per photo | Precision |
|---|---|---|
| 100% | 5.0 | 44% |
| 50% | 2.5 | 53% |
| 30% | 1.5 | 62% |
| 20% | 1.0 | 71% |
| 10% | 0.5 | 79% |

To reach 70% by zero-shot you must keep about one label per photo. The bar asks for three or more. [`results/zero-shot-judged-tinyclip.md`](../../results/zero-shot-judged-tinyclip.md).

One thing to keep in mind about the judged tests below: they used public stock photos, which are cleaner than phone snapshots. Zero-shot on phone photos was only compared with a noisy reference (round 1), so there is no like-for-like judged number for the two kinds of photo. [Chapter 5](05-own-photos.md) explains why that matters.

## Was the model the limit?

The obvious suspicion: a stronger model would fix it. SigLIP 2 base (about 95 MB) ran through the same test on the same 300 photos:

| Model | Labels visible | By position 1 to 5 | Different labels that pass 70% |
|---|---|---|---|
| TinyCLIP 39M | 44% | 75%, 47%, 40%, 33%, 26% | 117 of 331 |
| SigLIP 2 base | 30% | 57%, 36%, 24%, 16%, 15% | 57 of 297 |

Worse, not better, in this setup (int8 files, the prompt "a photo of X", the pooled output; another prompt or an fp32 file might change the gap, and it was not tried). Whatever limited zero-shot labelling, it was not a lack of model size. [`results/zero-shot-judged-siglip.md`](../../results/zero-shot-judged-siglip.md).

## What the baseline is good for

Zero-shot TinyCLIP is a good candidate generator. Its top few labels for a photo are a short list that usually contains several true labels. That short list became the input to the cloud labeler in later rounds: instead of asking a model to choose from 5,000 labels, ask it yes or no about 25 or 30 proposed ones. It is also the "base" column of the demo in this repository, so you can see for yourself what the added layers change.

An illustration, not a measurement. Run on a public sample photo that ships with scikit-learn (a Chinese temple), the zero-shot base returns:

```
traveling, park, standing, sunny day, church
```

A few are plausible ("traveling", "church"), "standing" is padding, and "sunny day" is a guess. That is the shape of the 75%, 47%, 40%, 33%, 26% curve in one example.

## Reproduce the steps

```
python -m pipeline.embed_photos PHOTOS vectors/          # once per photo set
python -m pipeline.zero_shot vectors/ labels.txt out/    # picks, counts, scores
python -m pipeline.judge_batches PHOTOS judge/ out/raw.json out/zscore.json
# a judge model answers each batch; then:
python -m pipeline.score_judged --judged judge/check-result-*.json --picks raw=out/raw.json zscore=out/zscore.json
```

The photos themselves are not in this repository (see the README). Any folder of photos works.

Next: [the learned layers, and the answer key that decided everything](04-the-answer-key.md).
