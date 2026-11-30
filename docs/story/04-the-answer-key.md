# 4. Learned layers, and the answer key that decided everything

Zero-shot ranked labels well enough to propose them and badly enough to be unusable as an answer. The natural next step is to teach the model what the labels mean in phone photos: put a small learned layer on the picture vector for each label, so each label gets its own calibrated yes or no.

```
photo --> TinyCLIP picture half (frozen) --> 512 numbers x
for each label L:   p(L) = sigmoid( bias_L + weight_L . x )        keep L when p(L) >= cut_L
```

Code: [`labeller/layers.py`](../../labeller/layers.py) (fit, out-of-fold cut-offs, folding the standardisation into the weights), [`pipeline/train_layers.py`](../../pipeline/train_layers.py), [`pipeline/qualify.py`](../../pipeline/qualify.py) (the honest nested scoring). Training a label takes seconds on a laptop CPU, so experiments were cheap. The expensive part is the answer key: someone or something has to say which photos each label is true for.

## First layers: bunched at the same ceiling

The first layers used the 221 phrase list and 413 photos, with a cloud vision model's picks as the key (about 37 phrases had 8 or more examples). All five models landed together:

| Model | Phrases that qualify (of 37) | Precision of kept labels | Labels per photo | Photos with 3+ |
|---|---|---|---|---|
| SigLIP 2 base | 11 | 69% | 1.8 | 28% |
| TinyCLIP 8M | 12 | 69% | 1.7 | 24% |
| TinyCLIP 39M | 14 | 68% | 1.9 | 28% |
| TinyCLIP 40M (LAION) | 10 | 67% | 1.8 | 27% |
| OpenAI CLIP B/32 | 10 | 66% | 1.9 | 32% |

Precision hovers near the target and the count is far below it. The hypothesis was that the limit was the amount of labelled data: a phrase with 8 examples cannot be learned well. So the labelled set was grown from 413 photos to 1,912 (about 1,500 more pulled from the phone).

| Model | Phrases that qualify | Labels per photo | Photos with 3+ |
|---|---|---|---|
| TinyCLIP 8M | 27 | 1.2 | 10% |
| TinyCLIP 39M | 35 | 1.6 | 20% |
| SigLIP 2 base | 33 | 1.2 | 8% |

(70% precision, phrases used at least 8 times.) More examples gave more phrases that clear the bar (27 against 10 to 14) and almost no more labels per photo. TinyCLIP 39M was best, the 95 MB SigLIP 2 no better than the 8 MB model. Lowering the precision bar did not help: at 60% the 8M model still gave 1.2 labels per photo, and only at 50% did it reach 1.7 labels and 25% of photos with 3 or more, with half the labels wrong. Tables: [`results/first-layers-tinyclip39m.md`](../../results/first-layers-tinyclip39m.md), [`first-layers-tinyclip8m.md`](../../results/first-layers-tinyclip8m.md), [`first-layers-siglip.md`](../../results/first-layers-siglip.md).

Neither the model, the amount of data, nor the bar was the lever. It had to be something about the data itself.

## A better vocabulary, from real photos

A 221 phrase list is small. A label learned from 30 example photos needs a list large enough to be useful and grounded in what photos contain. Two public tag lists (about 4,600 everyday object tags and 400 action names, both Apache 2.0) gave breadth, but the lists do not match phone photos. A free-tag test checked: a cloud model wrote its own tags for 300 phone photos.

- 526 different tags for 300 photos (4.3 each), only 92 used 3 or more times.
- Two thirds of those 92 were in the public object list. The rest were things that list lacks: compound or attribute tags such as "two people", "group selfie", "face mask", "black jacket", "mirror selfie".
- None of the 400 action names showed up twice. Phone photos are mostly still: standing, sitting, posing, smiling.

So the vocabulary became the public object tags plus about 185 phrases added from this test (photo type, people count, pose, clothing, settings), which is [`pipeline/vocab/added-phrases.txt`](../../pipeline/vocab/added-phrases.txt). [`results/free-tags.md`](../../results/free-tags.md).

## Adding public photos

To learn a label you need about 30 example photos. A person's library does not contain 1,000 labels with 30 examples each. A public dataset of 25,000 stock photos (Unsplash Lite, whose terms allow training machine learning models) might. A coverage count over its text descriptions and keywords, with no pictures involved, was encouraging: of the 4,585 object tags, 2,923 matched at least one photo, 1,447 matched 10 or more, and 873 matched 30 or more. Picking photos greedily so each reachable label gets 30 matches takes about 6,000 photos. Result: [`results/public-photo-coverage.md`](../../results/public-photo-coverage.md).

A first pass picked 2,998 public photos that way, and a cloud model chose the best 3 to 5 labels per photo from about 30 candidates (text matches plus TinyCLIP's own guesses). The result was a step backwards:

| Examples a label needs | Labels tried | Labels that qualify at 70% | Kept labels per photo, all photos | Own photos with 3+ |
|---|---|---|---|---|
| 15 | 262 | 61 | 0.8 | 11% |
| 30 | 121 | 30 | 0.7 | 8% |

Across the public and own photos 1,756 different labels appeared in the key, but only 262 had 15 or more examples. The cloud model keeps picking generic labels: in the working log only 18% of the roughly 58,000 candidate text matches on the public photos were picked. [`results/pick4-key-public-photos.md`](../../results/pick4-key-public-photos.md).

## The turning point: the key

Imagine what "pick the best 4" teaches. A photo of a person on a beach with sunglasses, a hat and the sea behind gets four labels picked. The true list is longer: person, beach, sea, sky, sunglasses, hat, sand, summer, smiling, standing. Every true label that was not picked is a negative example in training. The layers are punished for being right, and each label ends up with too few positives and a noisy pile of false negatives. That is why the count stayed near 1 label per photo regardless of model, data or bar.

The fix was to change the question. Instead of "choose the best 4", ask for every candidate on the photo: **is this label clearly visible, yes or no?** About 26 candidates per photo, a yes or no for each. This costs more cloud calls per photo, but it removes the false negatives that were starving the layers.

It was tested small first (cost control). The same 600 public photos, the same TinyCLIP 39M layers, the same training code, two keys. Both layer sets then labelled 150 unseen photos, and a cloud judge kept the visible labels.

| Key | Positive examples per photo | Labels with 8+ examples | Labels with a 70% cut-off | Labels per held out photo | Held out photos with 3+ | Labels visible |
|---|---|---|---|---|---|---|
| A: best 4 | 4.0 | 59 | 39 | 0.7 | 1% | 83% of 110 |
| B: yes or no for every candidate | 9.4 | 152 | 107 | 4.1 | 76% | 83% of 612 |

The quality of the labels is the same, 83% visible, but key B finds six times as many labels, and photos passing the rule (3 or more labels, two thirds visible) went from 1% to 65%. Same model, same code, same photos: only the answer key changed. [`results/key-comparison.md`](../../results/key-comparison.md).

Caveats recorded at the time: the stock photos are not phone snapshots, and the same cloud model wrote the key and checked the result, so a different judge and the author's own photos had to confirm. That is the next chapter.

## The training recipe, as code

```
python -m pipeline.train_layers \
    --data vectors_a/ key_a.json --data vectors_b/ key_b.json \
    --out layers.json --want 0.70 --min-pos 8 \
    --predict held_out_vectors/ --predictions predictions.json
```

`train_layers.py` is key-agnostic: the same code trained both A and B above. What changed the outcome was the file passed in as `key`.

Next: [training on the photos that matter](05-own-photos.md).
