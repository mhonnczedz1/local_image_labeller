# 2. How we measure

Most of the lessons in this project came from measurement mistakes, not model mistakes. This chapter sets out how results were scored, because several early numbers were misleading for reasons explained here and in later chapters.

## Photos and thumbnails

Experiments ran on small thumbnails (about 320 to 360 px on the long side), not the originals. That is what the phone would feed the model, and it keeps cloud labelling cheap. The cloud labelers only ever saw thumbnails.

## The reference problem

To score a labeler you need the right answers. There are no ready-made answers for "3 to 5 labels that describe this phone photo", so they had to be produced, and how they were produced decided whether the scores meant anything.

Three kinds of reference were used, from weakest to strongest:

1. **A person's own labels** on a small number of photos (65). The most trustworthy and the least scalable. When a person and a cloud model labelled the same photos, they agreed on only 40% of words, so any single reference is noisy.
2. **A cloud model's "best picks"** (a vision model chose 3 to 5 phrases per photo from a list). Cheap but flawed: if a correct label was not picked, it counts as wrong. Scores against this reference are lower bounds.
3. **A cloud model's yes or no for every candidate** ("is this label clearly visible in the picture?"). Much richer, and the key that finally worked. See [chapter 4](04-the-answer-key.md).

## The blind judge

When a trained labeler produced labels for a held out photo, a second cloud model, never the one that wrote the training key, looked at the photo and the merged label lists and kept the labels that were clearly visible. It did not know which labeler produced which label. That gives the headline quality number: the share of labels judged visible.

This is not a perfect truth. It is a consistent, cheap and unbiased-by-source check. A pilot compared two labelers (a small fast model and a larger one) on 100 photos from 30 candidate labels each, with a blind judge:

| Labeler | Labels per photo | Labels the judge confirmed | Everyday photos passing the rule |
|---|---|---|---|
| Small and fast model (Haiku) | 3.2 | 94% | 92% |
| Larger model (Sonnet) | 4.2 | 94% | 96% |

The small model was nearly as good and much cheaper per photo, so it wrote the yes or no keys at scale. See [`results/pilot-haiku-sonnet.md`](../../results/pilot-haiku-sonnet.md).

## Honest cut-offs

Every label has a cut-off: the score above which the label is kept. Cut-offs were chosen to make a label right at least 70% of the time, and two rules kept that honest.

- The cut-off is picked inside the training part of a 5-fold cross validation, using out of fold predictions. A layer never scores a photo it trained on.
- A label only "qualifies" if it is right at least 70% of the time when scored on photos that did not pick its cut-off.

Without this, small test sets reward overfit cut-offs. With it, the numbers are lower than they would otherwise be, and they hold up on photos that were never touched (the fresh test in [chapter 5](05-own-photos.md)).

## Held out photos

Three sets were never used for training or tuning at the time they were scored:

- **Pilot:** 100 of the author's photos, used to compare options.
- **Fresh test:** 120 photos pulled from the phone after all training and tuning, used once.
- **Phone judge:** 198 and then 175 photos from the phone's own output, kept out of every training round. The first set drove a retraining round, so a second, fresh set confirmed the retrained layers.

Document like photos (receipts, screenshots, IDs, papers) are counted apart, because they are meant to get only 1 or 2 labels.

## The metrics, as used throughout

- **Labels per photo:** how many labels the labeler kept.
- **Photos with 3 or more:** the count bar.
- **Labels visible:** the share of kept labels the judge confirmed. The quality bar.
- **Everyday photos passing the rule:** 3 or more labels and at least two thirds visible. The combined bar.

Small sets mean wide error bars. The 78 everyday photos of the pilot give about plus or minus 9 points, and the 95 of the fresh test about plus or minus 8. Where a result is close to a bar, this chapter's caveat applies: treat it as "within noise".

Next: [what a model can do with no training at all](03-zero-shot.md).
