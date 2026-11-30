# Zero shot capacity of TinyCLIP 39M: Haiku check

300 Unsplash photos. Each label TinyCLIP named was shown to Haiku with the picture; the label passes if Haiku found it clearly visible. Both options were merged and shown blind.

| Option | Labels checked | Labels that pass | Different labels in the sample | Different labels that pass 70% of the time (2+ checks) | Pass rate by position 1, 2, 3, 4, 5 |
|---|---|---|---|---|---|
| raw | 1500 | 44% | 847 | 117 of 331 | 75%, 47%, 40%, 33%, 26% |
| zscore | 1500 | 32% | 1023 | 67 of 305 | 60%, 35%, 29%, 18%, 19% |
