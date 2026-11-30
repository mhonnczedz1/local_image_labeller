# Local Image Labeller

**3 to 5 reliable labels per photo from a 40 MB model that runs on a phone, with no fine-tuning.**

A frozen TinyCLIP 39M turns a photo into 512 numbers. On top of that sit 305 tiny learned layers, one per label (a weight vector, a bias and a cut-off), merged into 229 labels. Together they run offline, and they lifted the share of everyday photos that pass the labelling rule from 1% (the first learned layers) to about four in five.

This repository is a case study. The story of how it got there, including the dead ends, is the main content. The training scripts, the resulting layers and a side-by-side local demo back it up.

## Try it

```
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/setup.py                     # base model from huggingface.co, browser runtime from npm
.venv/bin/python scripts/serve.py                     # the side-by-side demo, local only
.venv/bin/python -m labeller.cli photo.jpg --compare  # or in the terminal
```

The demo labels your photo twice from one pass of the model: the base model alone on the left, with the added layers on the right. Details and caveats: [`docs/demo.md`](docs/demo.md).

![The demo labelling a cat photo, base model on the left, with the added layers on the right](docs/images/demo-cat.png)

## What is in the repository

| Path | What |
|---|---|
| `docs/story/` | The narrative, eight short chapters |
| `pipeline/` | The training and evaluation scripts (embed, candidates, train, qualify, tag, judge, export) |
| `labeller/` | The runtime: picture encoder, tagger, zero-shot base, CLI |
| `model/content_layers.json` | The result: 305 layers, 229 labels, 0.87 MB |
| `demo/` | The local side-by-side web app |
| `results/` | The measured numbers behind every chapter, numbers only |
| `tests/` | 23 tests: layers, tagger, export, CLI, browser parity, privacy |

The training photos are not included (a private library and a stock dataset whose terms bar redistribution). The scripts take any folder of photos, so you can run the same recipe on your own.

## The problem

A photo app that organises a phone library on the device needs to know what is in each photo (a park, a selfie, a receipt, two people, a motorcycle) to group photos into albums and write about them. Labels are used internally and never shown on a photo, so they can be imperfect, but they must be mostly right, there must be enough of them, and the model has to fit a phone: small, offline, and fast enough to label thousands of photos in the background.

The bars, set before the first experiment:

| Bar | Target |
|---|---|
| Quality | At least 70% of the labels kept for a photo are visibly correct |
| Count | At least 85% of everyday photos get 3 or more labels |
| Photo pass rule | A photo passes with 3 or more labels, at least two thirds of them correct (documents and screenshots get 1 or 2 and are not counted) |

## The journey in one table

| Step | What was tried | What happened |
|---|---|---|
| Zero-shot, five models | Rank a 221 phrase list against each photo, no training | Only 28% to 34% of the top 3 labels matched a (noisy) reference, so a lower bound. No model was close to the bar |
| Zero-shot capacity, TinyCLIP 39M | Name 5 labels per photo from 5,081 candidates | Many different labels come out, but only 44% are visibly correct. The first label is right 75% of the time, the fifth 26% |
| A learned layer per label (key: "best 4") | Train on a cloud labeler's best 3 to 5 labels per photo | 0.8 to 1.6 labels per photo at 70% precision. Too few |
| Same layers, key changed to yes or no for every candidate | Same photos, same model, a different answer key | Photos passing the rule went from 1% to 65% from only 600 photos |
| Train on the author's own photos | 900 then 1,399 photos with the yes or no key | 68% to 74% of everyday photos pass |
| Top up every photo to at least 3 labels | Add the best scoring labels just below their cut-off | 78% to 81% pass |
| Fresh test | 120 photos never seen in any training or tuning | 4.7 labels per photo, 86% visibly correct, 83% of everyday photos pass |
| On the phone | Relabel 3,552 photos on a mid-range Android phone, judged blind | After a retraining round: 79% of labels correct, 94% of photos with 3 or more labels, 78% pass |

The turning point was not a better model. Bigger models (SigLIP 2 at about 95 MB) did no better than TinyCLIP 39M at about 40 MB. It was the answer key.

## Read the story

1. [The goal](docs/story/01-the-goal.md): the constraints, the bars and why TinyCLIP.
2. [How we measure](docs/story/02-how-we-measure.md): the pass rule, the blind judge, honest cut-offs.
3. [What zero-shot can do](docs/story/03-zero-shot.md): the no-training baseline and why it falls short.
4. [Learned layers and the answer key](docs/story/04-the-answer-key.md): why more data, bigger models and lower bars did not help, and the one change that did.
5. [Training on the photos that matter](docs/story/05-own-photos.md): the domain gap, the count ceiling, the top-up rule and the fresh test.
6. [Shipping the layers](docs/story/06-shipping-the-layers.md): merging, the one-file format, the 40 MB picture model.
7. [On the phone, and the retraining round](docs/story/07-the-phone.md): what changed on a real device and the fresh-set check.
8. [Lessons, and what is still open](docs/story/08-lessons.md).

## Honest limits

- The trained layers were fitted on one person's photo library plus 600 stock photos. They are strongest on the kind of everyday phone photos they saw (people, selfies, receipts, vehicles, places) and weaker elsewhere.
- The labels were judged by language models acting as blind judges, spot-checked rather than fully checked by a person. Treat the percentages as good estimates, not exact values.
- Both bars were met on the phone (79% of labels correct, 94% of everyday photos with 3 or more labels). The stricter combined pass rule reached 78%, which is the number to watch. See the lessons chapter.
- The phone numbers are from one device and are optimistic for older phones with 4 GB of memory.

## License

MIT for the code in this repository. The base model, TinyCLIP, is MIT licensed by its authors and is downloaded by `scripts/setup.py` rather than redistributed here. See the provenance note in `docs/PLAN.md` before publishing the trained layers anywhere.
