# Zero shot capacity: SigLIP 2 against TinyCLIP 39M, same 300 Unsplash photos

Each label named by the model was shown to Haiku with the picture; it passes if Haiku found it clearly visible. 5 different labels per photo, no training.

| Model | Labels checked | Pass | By position 1 to 5 | Different labels in the sample | Different labels that pass 70% of the time (2+ checks) |
|---|---|---|---|---|---|
| TinyCLIP 39M (raw) | 1500 | 44% | 75%, 47%, 40%, 33%, 26% | 847 | 117 of 331 |
| SigLIP 2 (raw) | 1500 | 30% | 57%, 36%, 24%, 16%, 15% | 762 | 57 of 297 |

TinyCLIP 39M (raw): precision by keeping only the strongest matches
- keep 100% of labels (5.0 per photo): precision 44%, photos with 3 or more 100%
- keep 75% of labels (3.8 per photo): precision 47%, photos with 3 or more 77%
- keep 50% of labels (2.5 per photo): precision 53%, photos with 3 or more 45%
- keep 40% of labels (2.0 per photo): precision 57%, photos with 3 or more 33%
- keep 30% of labels (1.5 per photo): precision 62%, photos with 3 or more 20%
- keep 20% of labels (1.0 per photo): precision 71%, photos with 3 or more 7%
- keep 10% of labels (0.5 per photo): precision 79%, photos with 3 or more 1%

SigLIP 2 (raw): precision by keeping only the strongest matches
- keep 100% of labels (5.0 per photo): precision 30%, photos with 3 or more 100%
- keep 75% of labels (3.8 per photo): precision 34%, photos with 3 or more 75%
- keep 50% of labels (2.5 per photo): precision 43%, photos with 3 or more 45%
- keep 40% of labels (2.0 per photo): precision 47%, photos with 3 or more 30%
- keep 30% of labels (1.5 per photo): precision 51%, photos with 3 or more 20%
- keep 20% of labels (1.0 per photo): precision 59%, photos with 3 or more 7%
- keep 10% of labels (0.5 per photo): precision 73%, photos with 3 or more 1%
