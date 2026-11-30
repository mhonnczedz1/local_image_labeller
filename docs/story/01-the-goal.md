# 1. The goal

## What the app needs

A photo app that works fully on the phone groups a library into albums and writes a few honest sentences about each one. To do that it needs to know, for every photo, what is in it: "a park", "a selfie", "two people", "a receipt", "a motorcycle". Call these content labels.

Three properties shape everything that follows.

- **Labels are internal.** They are used to group and to write, never printed on a photo, so a wrong label costs a slightly odd grouping, not a visible mistake. That is why the quality bar is 70%, not 99%.
- **There must be enough of them.** A photo with one label cannot be grouped by what is in it. The target is 3 to 5 labels for an everyday photo, and 1 or 2 for documents and screenshots.
- **It has to run on the phone.** Nothing is uploaded. The model ships inside the app, runs offline, and has to label thousands of photos in the background.

## The bars

Set before any experiment, so that no result could move them.

| Bar | Target | Why |
|---|---|---|
| Quality | At least 70% of kept labels are visibly correct | Good enough for internal grouping. 90% was kept as a stretch goal, not a minimum |
| Count | At least 85% of everyday photos have 3 or more labels | Without enough labels the grouping has nothing to work with |
| Photo pass rule | A photo passes with 3 or more labels and at least two thirds correct (2 of 3, 3 of 4, 4 of 5) | A single number that combines both bars photo by photo. Documents and screenshots are not counted |

## The constraints that chose the model

The test phone was a mid-range Android device (8 GB of memory, CPU only, no special accelerator). It stands in for a low-end tier and is optimistic for older 4 GB phones.

The first candidate was SigLIP 2 base, int8. Measured on that phone:

- the model file is about 90 to 95 MB, against an app budget of about 120 MB in total,
- it labels about 3.6 photos per second including decoding, so 1,000 photos take about 4.6 minutes and 10,000 about 46 minutes,
- memory peaks around 650 MB while it runs (about 200 MB when idle), which is a real risk on a 4 GB phone.

That is feasible but heavy. So smaller models were scored on the same task (a Documents versus not Documents check on 193 photos, with a small learned layer on each model's picture vector):

| Model | File size | Precision | Recall |
|---|---|---|---|
| SigLIP 2 base, int8 | 94.6 MB | 80% | 93% |
| TinyCLIP 8M, int8 | 24.3 MB | 82% | 92% |
| TinyCLIP 8M, fp32 | 94.1 MB | 83% | 93% |
| MobileNetV3 small, fp32 | 10.2 MB | 79% | 91% |
| MobileNetV4 small, int8 | 3.9 MB | 71% | 94% |

A model a tenth the size matched SigLIP 2 on this task. TinyCLIP also has a text half, which would let a label list be matched without a second model. That settled the family. Later experiments compared TinyCLIP 8M, 39M and a LAION-trained 40M against SigLIP 2 and OpenAI CLIP B/32 on the harder labelling task, and the bigger TinyCLIP 39M (about 40 MB for the picture half alone) came out best. See [chapter 3](03-zero-shot.md) and [chapter 4](04-the-answer-key.md).

Results: [`results/small-models.md`](../../results/small-models.md), [`results/device-benchmark.md`](../../results/device-benchmark.md).

## What "no fine-tuning" means here

The base model is never changed. A photo goes through it once and comes out as 512 numbers (a vector). Everything that was learned lives in small layers applied to that vector: for each label, one weight vector of 512 numbers, one bias and one cut-off. The whole set is under 1 MB. Replacing it is replacing one file, which keeps the experiment loop cheap: no GPU, no hours of training, retraining a label takes seconds.

Next: [how the results are measured](02-how-we-measure.md).
