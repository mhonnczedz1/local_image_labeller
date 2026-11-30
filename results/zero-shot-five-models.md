# Zero shot and first learned layers, five models
413 thumbnails, 221 word list phrases. Right answers: 3 to 5 phrases per photo picked by a Sonnet 5.5 sub-agent (1 or 2 for documents and screenshots; 250 photos have 3 or more). Each model's labels are its five best matching phrases. Precision at 3 and 5 is the share of its top 3 and top 5 that the right answers contain; recall at 5 is the share of the right answers inside its top 5. "Standardised" means each phrase's score is compared with the same phrase on the other photos first, so a phrase that scores high on every photo does not crowd out the rest. "At 70%" is the cut off that keeps only labels that are right at least 70% of the time, with the labels per photo and the share of photos with 3 or more it leaves. The reference is one agent's picks, so a correct label the agent did not pick counts as wrong: these numbers are lower bounds, and the author's own check (below) is the better judge.

| Model | Picture file | P@3 | P@5 | Recall@5 | P@3 standardised | P@5 standardised | Recall@5 standardised | Labels per photo at 70% | Photos with 3+ at 70% | ms per photo (Mac) |
|---|---|---|---|---|---|---|---|---|---|---|
| SigLIP 2 base int8 (the first candidate) | 95 MB | 28% | 22% | 46% | 23% | 17% | 38% | none | none | 116 |
| TinyCLIP 8M (MIT), int8 | 8 MB | 31% | 24% | 49% | 20% | 16% | 36% | 0.0 | 0% | 26 |
| TinyCLIP 39M, int8 | 39 MB | 34% | 26% | 53% | 27% | 20% | 44% | 0.1 | 0% | 63 |
| TinyCLIP 40M patch 32 (LAION), int8 | 40 MB | 31% | 23% | 48% | 24% | 18% | 39% | 0.0 | 0% | 33 |
| OpenAI CLIP B/32 (MIT), int8 | 87 MB | 29% | 23% | 47% | 26% | 19% | 42% | 0.1 | 0% | 28 |

## On the author's own labels (65 photos the author labeled in the review page)

the author used 261 words on them, 214 of which are in the list (47 are not: a ceiling for any fixed list). Only 40% of the sub-agent's words on these photos are words the author also chose, so the two references differ a lot.

| Model | P@3 | P@5 | Recall@5 | P@3 standardised | P@5 standardised | Recall@5 standardised |
|---|---|---|---|---|---|---|
| SigLIP 2 base int8 (the first candidate) | 43% | 38% | 59% | 26% | 21% | 34% |
| TinyCLIP 8M (MIT), int8 | 33% | 26% | 43% | 17% | 14% | 27% |
| TinyCLIP 39M, int8 | 31% | 28% | 44% | 22% | 16% | 29% |
| TinyCLIP 40M patch 32 (LAION), int8 | 30% | 25% | 41% | 20% | 16% | 29% |
| OpenAI CLIP B/32 (MIT), int8 | 24% | 22% | 37% | 20% | 16% | 29% |

## One learned layer per word (words the agent used at least 8 times)

37 of the 221 phrases were used at least 8 times by the sub-agent. For each, a learned layer on the picture vector with a cut off picked to be right at least 70% of the time (picked inside the training part of a 5 fold cross validation). "Words that qualify" are those whose kept labels really are right at least 70% of the time when scored on photos that did not pick the cut off. The reference is one agent's picks, so these are lower bounds.

| Model | Words that qualify | Precision of the kept labels | Kept labels per photo | Photos with 3 or more | Rich photos (3+ right words) that get 3 or more | Share of the agent's words found |
|---|---|---|---|---|---|---|
| SigLIP 2 base int8 (the first candidate) | 11 of 37 | 69% | 1.8 | 28% | 44% | 58% |
| TinyCLIP 8M (MIT), int8 | 12 of 37 | 69% | 1.7 | 24% | 38% | 54% |
| TinyCLIP 39M, int8 | 14 of 37 | 68% | 1.9 | 28% | 44% | 60% |
| TinyCLIP 40M patch 32 (LAION), int8 | 10 of 37 | 67% | 1.8 | 27% | 43% | 56% |
| OpenAI CLIP B/32 (MIT), int8 | 10 of 37 | 66% | 1.9 | 32% | 50% | 60% |
