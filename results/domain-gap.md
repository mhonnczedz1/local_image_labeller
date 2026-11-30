# Is the base model less reliable on phone photos than on clean photos?

Method: the base model alone (no training), the 5 best different labels per photo from one public tag list (4,896 labels: the 5,081 label list without the 185 phrases added for phone photos, so neither set is favoured). 150 phone photo thumbnails and 150 public stock photos, document like photos skipped, every photo copied to the same size and encoding under a neutral name and shuffled together. One judge (Sonnet, six helpers, 50 photos each) said which labels are clearly visible, blind to the set. Sampling seed 3. One helper read two photos in one step against the instructions (it reported that they came back in order). Intervals are bootstrap over photos.

300 judged photos (150 phone, 150 public). Same zero-shot labelling, same label list, same blind judge.

| Set | Photos | Labels checked | Labels judged visible | 95% interval | Median sharpness | Median brightness |
|---|---|---|---|---|---|---|
| phone | 150 | 750 | 19% | 16% to 21% | 669 | 127 |
| public | 150 | 750 | 39% | 36% to 42% | 615 | 108 |

Difference (phone minus public): -20 points, 95% interval -24 to -16.

By position in the photo's list (position 1 is the strongest match):

| Set | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| phone | 30% | 24% | 16% | 14% | 11% |
| public | 63% | 40% | 29% | 34% | 29% |

By sharpness band (bands cut over all photos pooled, so the same photo quality is compared across sets):

| Sharpness band | phone (photos, visible) | public (photos, visible) |
|---|---|---|
| lowest third | 44, 20% | 56, 39% |
| middle third | 55, 19% | 45, 37% |
| highest third | 51, 18% | 49, 42% |

Low light (mean brightness under 70 of 255): phone 4 photos, 15% visible; public 32 photos, 41% visible.

By subject (exploratory, decided after seeing the first results; the people flag comes from the shipped layers, which were trained on phone photos):

| Subject | phone (photos, visible, first label) | public (photos, visible, first label) |
|---|---|---|
| people in the photo | 103, 17%, 24% | 27, 38%, 56% |
| no people | 47, 23%, 43% | 123, 39%, 64% |

Document like photos (receipts, screenshots, slides) skipped while sampling, per photo kept: phone 37 skipped for 150 kept; public 2 skipped for 150 kept.
