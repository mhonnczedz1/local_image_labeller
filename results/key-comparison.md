# Yes or no key against "best 4" key, 600 public photos, 150 held out photos

Layers on TinyCLIP 39M trained on the same 600 photos with two keys: A is Haiku's best 3 to 5 labels per photo, B is Haiku's yes or no for every candidate (about 26 per photo). Both then name labels for 150 other Unsplash photos, and Haiku checked which of those labels are clearly visible (blind, both lists merged).

| Key | Photos | Positive examples per photo | Different labels | Labels with 8+ examples | Labels with a 70% cut off | Labels per held out photo | Held out photos with 3+ | Labels Haiku found visible |
|---|---|---|---|---|---|---|---|---|
| A | 600 | 4.0 | 735 | 59 | 39 | 0.7 | 1% | 83% of 110 |
| B | 600 | 9.4 | 1120 | 152 | 107 | 4.1 | 76% | 83% of 612 |

Pass rule on the same 150 held out photos (3 or more labels, at least two thirds visible), as recorded in the working log: key A 1%, key B 65%.
