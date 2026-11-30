
# First learned layers: TinyCLIP 8M with a bigger labeled set

413 photos from the first test plus 1499 thumbnails pulled from the phone, 1912 labeled in all (a Sonnet 5.5 sub-agent picked 3 to 5 phrases from the 221 phrase list, 1 to 2 for documents and screenshots). One learned layer per phrase on the TinyCLIP 8M picture vector, with a cut off picked to be right at least the wanted share of the time inside the training part of a 5 fold cross validation. A phrase "qualifies" if its kept labels really are right at least that share of the time when scored on photos that did not pick the cut off. The reference is one agent's picks, so these are lower bounds.

| Wanted precision | Phrases used at least | Tried | Qualify | Precision of the kept labels | Kept labels per photo | Photos with 1 or more | Photos with 3 or more | Rich photos (3+ agent phrases) with 3 or more | Share of the agent's labels found |
|---|---|---|---|---|---|---|---|---|---|
| 70% | 8 | 84 | 27 | 71% | 1.2 | 78% | 10% | 15% | 72% |
| 70% | 15 | 77 | 26 | 71% | 1.2 | 78% | 9% | 14% | 72% |
| 70% | 30 | 44 | 17 | 71% | 1.2 | 76% | 7% | 11% | 73% |
| 70% | 60 | 21 | 12 | 71% | 1.1 | 73% | 6% | 9% | 75% |
| 60% | 8 | 84 | 33 | 62% | 1.2 | 77% | 8% | 12% | 77% |
| 60% | 15 | 77 | 33 | 62% | 1.2 | 77% | 8% | 12% | 77% |
| 60% | 30 | 44 | 18 | 61% | 1.0 | 72% | 6% | 8% | 78% |
| 60% | 60 | 21 | 10 | 61% | 0.8 | 64% | 3% | 5% | 79% |
| 50% | 8 | 84 | 40 | 52% | 1.7 | 86% | 25% | 33% | 79% |
| 50% | 15 | 77 | 38 | 52% | 1.7 | 86% | 24% | 32% | 79% |
| 50% | 30 | 44 | 20 | 51% | 1.4 | 78% | 17% | 24% | 80% |
| 50% | 60 | 21 | 9 | 51% | 1.1 | 69% | 11% | 18% | 83% |

Qualifying phrases at 70% (positives in the labeled set, kept count, precision):

- a person alone: 518, 688, 71%
- a close-up: 174, 119, 71%
- nature: 163, 199, 70%
- friends: 160, 135, 72%
- a receipt: 158, 223, 70%
- a group selfie: 147, 194, 71%
- a portrait: 131, 79, 71%
- a tourist landmark: 112, 139, 73%
- wearing a face mask: 112, 58, 71%
- posing together: 111, 78, 71%
- a motorcycle: 102, 130, 72%
- wearing a hat: 75, 31, 77%
- a sign: 45, 40, 72%
- a qr code: 44, 37, 70%
- a handwritten note: 38, 20, 75%
- people eating together: 32, 15, 73%
- a street at night: 30, 29, 76%
- a uniform: 29, 17, 71%
- a parking lot: 25, 26, 77%
- a classroom: 24, 12, 83%
- a presentation slide: 23, 27, 78%
- a staircase: 22, 26, 73%
- a living room: 21, 14, 71%
- a blurry photo: 19, 5, 80%
- a pet: 15, 18, 72%
- hiking: 15, 12, 75%
- a suit: 12, 12, 83%
