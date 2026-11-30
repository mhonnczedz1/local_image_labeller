
# First learned layers: SigLIP 2 base with a bigger labeled set

413 photos from the first test plus 1499 thumbnails pulled from the phone, 1912 labeled in all (a Sonnet 5.5 sub-agent picked 3 to 5 phrases from the 221 phrase list, 1 to 2 for documents and screenshots). One learned layer per phrase on the SigLIP 2 base picture vector, with a cut off picked to be right at least the wanted share of the time inside the training part of a 5 fold cross validation. A phrase "qualifies" if its kept labels really are right at least that share of the time when scored on photos that did not pick the cut off. The reference is one agent's picks, so these are lower bounds.

| Wanted precision | Phrases used at least | Tried | Qualify | Precision of the kept labels | Kept labels per photo | Photos with 1 or more | Photos with 3 or more | Rich photos (3+ agent phrases) with 3 or more | Share of the agent's labels found |
|---|---|---|---|---|---|---|---|---|---|
| 70% | 8 | 84 | 33 | 73% | 1.2 | 78% | 8% | 12% | 77% |
| 70% | 15 | 77 | 31 | 73% | 1.2 | 77% | 8% | 12% | 77% |
| 70% | 30 | 44 | 17 | 72% | 1.0 | 73% | 5% | 7% | 79% |
| 70% | 60 | 21 | 10 | 72% | 0.9 | 66% | 4% | 6% | 80% |
| 60% | 8 | 84 | 37 | 62% | 1.7 | 87% | 22% | 33% | 80% |
| 60% | 15 | 77 | 35 | 62% | 1.7 | 87% | 22% | 32% | 80% |
| 60% | 30 | 44 | 18 | 62% | 1.5 | 83% | 17% | 25% | 84% |
| 60% | 60 | 21 | 11 | 62% | 1.3 | 77% | 13% | 21% | 85% |
| 50% | 8 | 84 | 36 | 52% | 2.6 | 93% | 51% | 72% | 87% |
| 50% | 15 | 77 | 35 | 52% | 2.6 | 93% | 50% | 72% | 87% |
| 50% | 30 | 44 | 21 | 52% | 2.4 | 92% | 45% | 65% | 89% |
| 50% | 60 | 21 | 13 | 52% | 2.1 | 88% | 39% | 58% | 90% |

Qualifying phrases at 70% (positives in the labeled set, kept count, precision):

- a selfie: 325, 377, 71%
- nature: 163, 201, 71%
- friends: 160, 152, 73%
- a receipt: 158, 214, 73%
- a group selfie: 147, 187, 74%
- two people: 143, 105, 74%
- a portrait: 131, 78, 74%
- a tourist landmark: 112, 147, 70%
- wearing a face mask: 112, 135, 73%
- a motorcycle: 102, 130, 71%
- a payment or bank screenshot: 46, 59, 73%
- a qr code: 44, 36, 75%
- a handwritten note: 38, 35, 74%
- the sea: 35, 42, 76%
- people eating together: 32, 20, 75%
- a toy: 32, 38, 71%
- a street at night: 30, 26, 73%
- inside a vehicle: 28, 28, 71%
- a family: 26, 21, 71%
- a black top: 25, 4, 75%
- a classroom: 24, 15, 73%
- a mountain: 23, 21, 76%
- a lake: 23, 28, 75%
- a presentation slide: 23, 23, 74%
- a living room: 21, 11, 82%
- a garden: 20, 20, 70%
- flowers: 18, 15, 80%
- a forest: 16, 14, 71%
- a photo studio shoot: 16, 20, 75%
- a pet: 15, 16, 75%
- hiking: 15, 12, 83%
- a church: 13, 11, 82%
- a calendar or schedule: 13, 14, 71%
