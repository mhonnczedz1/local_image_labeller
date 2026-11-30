# 7. On the phone, and the retraining round

Everything so far ran on a laptop against thumbnails of photos. The point was a phone. This chapter covers what changed when the same model and layers ran on a mid-range Android phone (8 GB, CPU only) over the whole library, and the one retraining round the phone results justified.

## The phone is not the laptop

Vectors computed on the phone differ from those computed on the laptop for the same photo: a different image decoder, a different resize implementation, a different runtime. Measured on the 120 fresh test photos ([`results/phone-vs-mac-vectors.md`](../../results/phone-vs-mac-vectors.md)):

| | |
|---|---|
| Cosine between the laptop and phone vector of the same photo | mean 0.989, lowest 0.965 |
| Share above 0.99 / above 0.95 | 56% / 100% |
| Phone vector closest to its own laptop vector | 100% of photos |
| Photos with an identical label list from both vectors | 67% |
| Average label overlap | 89% |

So the phone's labels are not the laptop's labels: the vectors are close, but a third of photos get a slightly different list because borderline labels flip. The browser demo in this repository shows the same effect at a smaller scale (about 0.998 between WebAssembly and native runtimes, [`docs/demo.md`](../demo.md)). Any claim about the labeller should be made on the runtime and decoder that will actually run it, which is why the phone was judged directly, not extrapolated from the laptop.

For scale, the first candidate model measured on the same phone (SigLIP 2 base int8, 95 MB) labelled about 3.6 photos per second including decoding with a peak memory of about 650 MB ([`results/device-benchmark.md`](../../results/device-benchmark.md)). The lighter TinyCLIP 39M picture half (40 MB) took its place.

## The first full run

The layers from chapter 5 were put on the phone and run over the whole library: 3,552 photos in about 40 minutes end to end, no crash, as a resumable background step. The phone also dumped each photo's labels so they could be judged. 198 photos from that dump, none ever used for training or tuning, went to the blind judge:

| | Mac fresh test (chapter 5) | Phone, first run |
|---|---|---|
| Labels judged visible | 86% | 79% of 632 |
| Everyday photos with 3+ labels | 88% | 82% |
| Everyday photos passing the rule | 83% | 68% |

[`results/phone-judged-round1.md`](../../results/phone-judged-round1.md). The quality bar (70%) held and the count bar (85%) was just missed at 82%. The pass rate fell 15 points. Likely reasons, not separately tested: the vector drift above, and a phone library that is a wider and harder sample than the 120 photos of the Mac test (121 different labels were used, 2% of photos got none). The judge also named the weakest labels, which were wrong too often to keep: smiling (48% visible), receipt (58%) and looking away (50%).

## The retraining round

Real use found the labels that failed, so training was extended on exactly that evidence:

- 997 more of the author's photos, none of the 198 judged ones, got the yes or no pass and were added to the training set (1,399 + 997 own photos, plus the 600 public ones).
- Stricter cut-offs, right 80% of the time instead of 70%, for the labels that failed on the phone: selfie, smiling, looking away and posing.
- The top-up floor was lowered from 0.5 to 0.3 of a label's cut-off, so fewer photos were left short of three.

Scored on the same 198 held out phone photos with the same judge (labels already judged kept their verdict; new ones were judged blind):

| Layers | Labels per photo | Labels visible | Everyday photos with 3+ | Passing the rule |
|---|---|---|---|---|
| Old (as run on the phone) | 3.2 | 79% | 81% | 67% |
| New, floor 0.5 | 3.4 | 83% | 86% | 74% |
| New, floor 0.4 | 3.4 | 82% | 89% | 76% |
| New, floor 0.3 | 3.4 | 82% | 92% | 79% |

[`results/phone-retrain-comparison.md`](../../results/phone-retrain-comparison.md). Everything improved. One caution is built into the table: the floor was chosen by looking at these 198 photos, so the 79% is a little flattered. That is exactly what the next step is for.

## A fresh set, to avoid fooling ourselves

The retrained layers were shipped (305 layers, 229 labels, the file in this repository), the whole library was relabelled on the phone (3,552 photos, about 35 minutes: 92% of everyday photos got 3 or more labels, 3.7 on average, 205 different labels used), and a new judging set was drawn: 175 photos never used for training or any earlier test.

| | Round 1 | Round 2 (fresh photos) |
|---|---|---|
| Labels judged visible | 79% | 79% of 589 |
| Everyday photos with 3+ labels | 82% | 94% |
| Everyday photos passing the rule | 68% | 78% |

[`results/phone-judged-round2.md`](../../results/phone-judged-round2.md). The quality bar (70%) holds at 79%, and the count bar (85% with 3 or more labels) is met at 94%. The combined pass rate, which asks for 3 or more labels and two thirds of them correct, is 78%. Weakest labels now: sea, car, receipt and group selfie.

## What the phone changed

- A tuned number can be flattered by the data it was tuned on. The first retrain measurement used the data that picked the floor. Only the fresh set is a fair report.
- The retraining round did not need a new idea. It was more of the same kind of data, a stricter bar for the labels that were failing, and a floor change. The pipeline from chapters 4 and 5 made that a cheap loop.
- Label accuracy stayed in a narrow band (79% on the first set, 82% to 83% on the same set after retraining, 79% on the fresh set) while the count and the pass rate rose. That fits the main finding of the project: once the key was right, count, not accuracy, was the lever.

Next: [lessons, and what is still open](08-lessons.md).
