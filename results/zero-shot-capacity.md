# Zero shot capacity of TinyCLIP 39M on 2,998 public photos

2998 photos, 5081 labels, 3 to 5 different labels per photo (near duplicates skipped: same words without the article, or label vectors closer than 0.9). No training. Scoring options: raw match; z score (a label's match compared with how it matches all photos); z score with each label used on at most 30 photos.

| Option | Different labels used | Used 3+ times | Used 10+ times | Used 30+ times | Labels per photo | Photos with 3+ |
|---|---|---|---|---|---|---|
| raw | 2539 | 1328 | 466 | 62 | 5.0 | 100% |
| zscore | 3347 | 1730 | 392 | 19 | 5.0 | 100% |
| zscore_cap30 | 3347 | 1735 | 396 | 19 | 5.0 | 100% |
