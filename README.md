# Local Image Labeller

**3 to 5 reliable labels per photo from a 40 MB model that runs on a phone, with no fine-tuning.**

A frozen TinyCLIP 39M turns a photo into 512 numbers. On top of that sit 305 tiny learned layers, one per label (a weight vector, a bias and a cut-off), merged into 229 labels. Together they run offline, and they lifted the share of everyday photos that pass the labelling rule from 1% (the first learned layers) to about four in five.

This repository is a case study. The story of how it got there, including the dead ends, is the main content. The training scripts, the resulting layers and a side-by-side local demo back it up.

## The story in plain words

**The goal.** A photo app needs to know what is in each photo ("a park", "a selfie", "a receipt", "a motorcycle") so it can group photos into albums. It has to do this on the phone itself, offline, with a small model. The target was 3 to 5 labels per photo, mostly correct (at least 7 out of 10).

**The problem.** Small models can describe photos, but turning that into a good list of labels was hard. As first set up, every model returned a ranked list whether or not the labels fit. Only the first label or two were reliable.

**What was tried.**
1. Zero-shot: match each photo against a list of label words with no training. It named many different labels, but only the first one or two per photo were dependable.
2. A bigger model. No better, so size was not the problem.
3. A small trained add-on per label on top of the frozen model. Better calibrated, but each photo still got about one label.
4. More photos. More labels that worked, but not more labels per photo.
5. A lower quality bar. A few more labels, but half of them wrong.
6. Public stock photos. Good for finding labels, poor at matching real phone snapshots.

**Why the model needed adapting at all.** TinyCLIP learned from web photos, and a phone library is a different kind of material. This was measured: with the same labels and the same blind judge, the base model alone got 39% of its labels right on 150 public photos and 19% on 150 phone photos. Layers trained on stock photos did not carry over either (17% of phone photos passing, against about 70% when trained on phone photos). That gap is the reason for the small adaptation on top of the frozen model, the linear probe. The obvious cause, blurry or dark phone photos, did not hold up (sharper photos did not score better in either set). The real cause is still open: composition, a label list built around objects, or the judge.

**What clicked.** The answer key. The training answers came from a cloud model told to "pick the best 4 labels per photo". Every true label it did not pick counted as wrong in training, so the add-ons learned to stay quiet. Asking a yes or no for every candidate label instead, with the same model, code and photos, took the share of photos that pass from 1% to 65%. Training on real phone photos and adding a "top up to 3 labels with the near misses" rule took it to about 80%.

**The result.** A frozen 40 MB TinyCLIP plus 305 tiny layers (0.87 MB), merged into 229 labels, running on a phone. On 175 fresh photos after one retraining round: 79% of labels correct, 94% of photos with 3 or more labels, 78% of photos passing the full rule. Both main targets were met.

**The main lesson.** The model was not the bottleneck. The quality and fullness of the answer key was, and it was cheap to improve because only tiny add-ons were trained, never the 40 MB model.

## How it works, in plain terms

Think of a photo-sorting office.

- **The frozen model is a describer.** It looks at a photo and fills out a standard form with 512 boxes, each holding a number. It never learns anything new here and always fills the form the same way.
- **Each added layer is a specialist inspector.** There is one per label: the cat inspector, the receipt inspector, the sea inspector. Each reads only the filled-in form, never the photo, and has its own checklist of how much to care about each box. Those "how much to care" numbers are the weights.
- **Training is an apprenticeship.** An inspector sees many forms with the answer attached ("this one was a cat, this one wasn't") and adjusts the checklist a little after each mistake. A strong "do not memorise" rule keeps them from fixating on quirks of the few photos they saw.
- **The answer key is the teacher's marking.** A cloud model was the teacher. "Name the best four" marks only four answers and counts every unmentioned true thing as wrong. A yes or no for every candidate is a fair, full marking.
- **The cut-off is how strict the inspector is.** Each gives a confidence. The bar is set so that when they say "cat" they are right about 7 times in 10, found by testing them on photos they never studied.
- **The top-up is a "we need at least three tags" rule.** If a photo gets fewer than three, the labels that almost passed are added. Those near misses turned out to be right nearly as often as the rest.
- **Merging combines duplicate inspectors.** The scooter, moped and motorcycle inspectors become one motorcycle desk.

In machine learning terms this is a **linear probe on a frozen model**: not fine-tuning, because the 40 MB model's weights never change. Only the small heads were trained, which takes seconds per label. It adds a new capability without adding perception, since the heads can only read what the 512 numbers already contain. The two files are packaged separately, so you can retrain or swap the layers without touching the model.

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
| `tests/` | 28 tests: layers, tagger, export, CLI, browser parity, domain gap, privacy |

The training photos are not included (a private library and a stock dataset whose terms bar redistribution). The scripts take any folder of photos, so you can run the same recipe on your own.

## The goal and the bars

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
| Checking why (after the fact) | Base model alone on 150 phone and 150 public photos, same labels, same blind judge | 19% against 39% of labels visible. Not explained by sharpness, brightness or people in the photo |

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

## Will it work on other people's photos?

**Not tested.** Every held-out check in this project (the pilot, the fresh test and both phone rounds) used one person's phone photos. What follows is the expectation and its reasoning, not a measurement.

First, what "229 labels" means. It is what survived on this one library, not a universal set:

| Stage | Count |
|---|---|
| Candidate vocabulary (two public tag lists plus 185 phrases added from phone photos) | 5,081 |
| Distinct labels that appeared in the yes or no answers | well over 1,000 |
| Layers trained (at least 8 positive examples and a cut-off reaching 70% precision) | 305 |
| Labels after merging near duplicates and dropping 19 too-broad ones | 229 |

The original goal was about 1,000 labels with 30 or more examples each. That was not reached.

**Likely to transfer**
- General labels with many training examples: selfie, group photo, sea, mountain, food, building, cat, receipt. They lean on what TinyCLIP already learned from a very large general image set.
- Nature and animal labels, which the 600 stock photos probably helped with (not separately measured).

**Likely to transfer worse**
- Labels shaped by one life. The list includes "lanyard", "id card", "classroom", "motorcycle" and "uniform", and some oddities ("urinal", "soap dispenser", "pirate ship") that exist only because those things were in this library.
- Missing labels. A library full of babies, weddings, sports or food photography will find its important labels absent, and the labeller will offer the nearest ones (the coffee cup in the demo gets "one person" and "close up").
- Calibration. Each cut-off was tuned so labels are right about 7 times in 10 on this library. On a different mix, a label may be right more or less often.

**How to find out.** Drop other people's photos into the demo for a quick informal check.

**How to adapt it.** The recipe is cheap to repeat and is the point of the project:
1. Embed the new photos with the same frozen model.
2. Let TinyCLIP propose about 30 candidate labels per photo, starting from the 5,081 label pool.
3. Get a yes or no for every candidate (a few hundred to about a thousand photos).
4. Train the layers (minutes), set cut-offs, and test on photos held out from training.

The 229 labels are best read as a starting set and a worked example. The scripts in `pipeline/` do each step.

## Theories not yet tested

These are explanations we believe, each with the test that would settle it.

1. **The probe changes the decision, not the eyesight.** The picture model sees the same thing with or without the layers. What changes is a vocabulary that fits phone photos (229 labels instead of 4,896 general tags), a learned idea of "clearly visible" for each label, and a cut-off that lets a weak match be dropped, where the base model always returns five labels. *Test:* run the base model with the same 229 labels on phone photos and compare it with the layers, judged the same way. That separates vocabulary from calibration.
2. **Composition and clutter explain the gap, not image quality.** Sharpness and brightness did not (sharper photos scored no better in either set). Busier, looser framing is a leading candidate. *Test:* split photos by a clutter measure and see whether the gap grows with it.
3. **Labels found on one person's everyday photos carry over to other everyday libraries.** Plausible because the base model is general and everyday photos overlap a lot. *Test:* run the same recipe on other people's photos and compare.

## Honest limits

- The trained layers were fitted on one person's photo library plus 600 stock photos. They are strongest on the kind of everyday phone photos they saw (people, selfies, receipts, vehicles, places) and weaker elsewhere. How they would do on other people's photos is untested (see above). That the base model is much less reliable on phone photos than on public ones is measured (chapter 5); why is not fully explained.
- The labels were judged by language models acting as blind judges, spot-checked rather than fully checked by a person. Treat the percentages as good estimates, not exact values.
- Both bars were met on the phone (79% of labels correct, 94% of everyday photos with 3 or more labels). The stricter combined pass rule reached 78%, which is the number to watch. See the lessons chapter.
- The phone numbers are from one device and are optimistic for older phones with 4 GB of memory.

## License

MIT for the code in this repository. The base model, TinyCLIP, is MIT licensed by its authors and is downloaded by `scripts/setup.py` rather than redistributed here. See the provenance note in `docs/PLAN.md` before publishing the trained layers anywhere.
