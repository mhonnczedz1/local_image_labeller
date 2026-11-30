# 8. Lessons, and what is still open

## What worked

1. **Freeze the model, train tiny heads.** A 512 number vector and a logistic regression per label. No GPU, no fine-tuning, seconds per label, one 0.87 MB file to ship or replace. Every experiment in this story was affordable because of this one choice.
2. **Fix the answer key before touching anything else.** Bigger models, more data and a lower bar all hit the same ceiling. Changing "pick the best 4 labels" to "yes or no for every candidate" took the pass rate from 1% to 65% on the same photos with the same model and code (chapter 4). If a result plateaus under every change you make to the model, look at the labels you train it on.
3. **Adapt to the distribution you will serve, and measure the gap instead of assuming its cause.** The base model alone got 39% of labels visible on public photos and 19% on phone photos, same labels, same blind judge. Stock-photo layers scored 17% on phone snapshots; the same recipe on phone photos scored 68% to 74% (chapter 5). The obvious explanation, blurry or dark phone photos, did not hold up: sharper photos did not score better in either set. A linear probe is a cheap way to make the adaptation, but its data must look like the library.
4. **Treat count and accuracy as separate problems.** Once labels were right when they spoke, the missing piece was quiet photos. A top-up rule that adds near misses lifted the pass rate 6 to 8 points for 2 points of accuracy (chapter 5).
5. **Judge with a different model than the one that labelled, on photos nobody tuned on.** Blind, merged lists, a fresh set at the end. The pilot said 81%, the fresh test 83%; a gap would have exposed overfitting.
6. **Measure on the real runtime.** The phone's vectors differ from the laptop's. The first phone run scored 15 points below the laptop test (chapter 7).

## What the probe changes, in one sentence

It does not give the model a sharper eye. It gives it a vocabulary that fits the library and a calibrated yes or no for each label, including the ability to say nothing. How much of the gain is vocabulary and how much is calibration is an open question (see below).

## What did not help (and was tried)

- A bigger model: SigLIP 2 base at about 95 MB was no better than TinyCLIP 39M at about 40 MB, in zero-shot and with layers.
- More examples with the same key: 413 to 1,912 photos gave more qualifying labels but no more labels per photo.
- A lower precision bar: 70% to 50% bought count by paying with half the labels wrong.
- Public stock photos as the main training set: good for finding labels with 30 examples, poor at matching phone photos.
- Zero-shot with a bigger vocabulary: it names thousands of different labels, and only the first one or two per photo are dependable.

## What is still open

- **The combined pass rate is 78%.** The two formal bars hold (79% of labels correct; 94% of everyday photos with 3 or more labels), but the stricter combined rule is the number to watch. The weakest labels (sea, car, receipt, group selfie) are the next place to look, perhaps with the near-miss floor tightened for them.
- **The judge is a model.** A language model with vision judged every label, spot-checked but never fully checked by a person. A person's labels on 65 photos agreed with a cloud labeler on only 40% of words, so reference noise is real. A larger human check would tighten every percentage in this story.
- **229 labels, not 1,000.** The aim was about 1,000 labels with 30 or more examples each. The final set is 229, and many are generic or colour words. A free-form tag pass, human-verified public datasets (Open Images was scoped: 276 of its labels had 30 or more verified examples in its validation split alone) and more of the author's own photos are the routes.
- **Provenance of the layers.** They were trained on one person's photo library and 600 stock photos whose dataset terms bar redistributing the data. Whether publishing weights trained on it is covered was never confirmed with the provider. Decide before publishing the layers anywhere.
- **Older phones.** The phone numbers come from one 8 GB device and are optimistic for 4 GB phones.
- **Vocabulary against calibration.** Running the base model with the same 229 labels as the layers, on phone photos, judged the same way, would show how much the probe adds beyond the smaller, phone-shaped label list.
- **Composition and clutter.** A leading but untested explanation for the gap. A clutter measure (distinct objects, edge density) split against label accuracy would be a first, rough test.
- **Other people's photos.** The hope is that labels found on one person's everyday photos carry over to other everyday libraries. Unmeasured.
- **The cause of the domain gap.** The gap is measured (a 20 point drop for the base model on phone photos), and it is not sharpness, brightness or people against no people, by the crude measures used. What is left is untested: composition and clutter, a label list that is about objects while a phone library is about people and moments, and judge strictness on busy scenes.
- **Small test sets.** Pilot and fresh test percentages carry error bars near 8 to 9 points; the phone sets of 175 and 198 photos are better but still not large.

## If you rebuild this

Use [`pipeline/`](../../pipeline/) in this order, on your own photos:

```
embed_photos -> make_candidates -> (cloud yes/no pass) -> train_layers
             -> tag_photos -> judge_batches -> (cloud judge) -> score_judged
             -> export_layers -> labeller.cli / the demo
```

Start with the key, as chapter 4 argues. Spend the budget on yes or no for every candidate over a few hundred photos from your own library, then judge on photos you never touched.
