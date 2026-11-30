
# First learned layers: TinyCLIP 39M with a bigger labeled set

413 photos from the first test plus 1499 thumbnails pulled from the phone, 1912 labeled in all (a Sonnet 5.5 sub-agent picked 3 to 5 phrases from the 221 phrase list, 1 to 2 for documents and screenshots). One learned layer per phrase on the TinyCLIP 39M picture vector, with a cut off picked to be right at least the wanted share of the time inside the training part of a 5 fold cross validation. A phrase "qualifies" if its kept labels really are right at least that share of the time when scored on photos that did not pick the cut off. The reference is one agent's picks, so these are lower bounds.

| Wanted precision | Phrases used at least | Tried | Qualify | Precision of the kept labels | Kept labels per photo | Photos with 1 or more | Photos with 3 or more | Rich photos (3+ agent phrases) with 3 or more | Share of the agent's labels found |
|---|---|---|---|---|---|---|---|---|---|
| 70% | 8 | 84 | 35 | 72% | 1.6 | 85% | 20% | 30% | 81% |
| 70% | 15 | 77 | 33 | 72% | 1.6 | 84% | 19% | 29% | 81% |
| 70% | 30 | 44 | 20 | 72% | 1.5 | 81% | 15% | 23% | 82% |
| 70% | 60 | 21 | 11 | 72% | 1.3 | 75% | 12% | 19% | 83% |
| 60% | 8 | 84 | 41 | 61% | 1.9 | 93% | 27% | 37% | 84% |
| 60% | 15 | 77 | 38 | 61% | 1.9 | 92% | 26% | 36% | 84% |
| 60% | 30 | 44 | 22 | 61% | 1.7 | 90% | 20% | 29% | 86% |
| 60% | 60 | 21 | 11 | 61% | 1.4 | 81% | 14% | 22% | 87% |
| 50% | 8 | 84 | 47 | 52% | 2.2 | 92% | 38% | 54% | 85% |
| 50% | 15 | 77 | 44 | 52% | 2.2 | 91% | 37% | 54% | 85% |
| 50% | 30 | 44 | 25 | 51% | 1.9 | 86% | 30% | 44% | 86% |
| 50% | 60 | 21 | 13 | 51% | 1.5 | 73% | 24% | 38% | 90% |

Qualifying phrases at 70% (positives in the labeled set, kept count, precision):

- a person alone: 518, 699, 71%
- a selfie: 325, 407, 71%
- wearing sunglasses: 214, 248, 71%
- friends: 160, 152, 77%
- a receipt: 158, 214, 73%
- glasses: 150, 153, 71%
- a group selfie: 147, 199, 71%
- two people: 143, 143, 73%
- looking at the camera: 119, 10, 70%
- a motorcycle: 102, 137, 72%
- wearing a hat: 75, 78, 73%
- a payment or bank screenshot: 46, 58, 74%
- a qr code: 44, 34, 74%
- food on a plate: 40, 33, 76%
- a handwritten note: 38, 38, 71%
- the sea: 35, 44, 77%
- a park: 33, 30, 73%
- a school paper: 33, 20, 70%
- a waterfall: 32, 42, 71%
- a car: 32, 42, 71%
- a uniform: 29, 19, 74%
- a parking lot: 25, 31, 71%
- a classroom: 24, 18, 78%
- a mountain: 23, 25, 72%
- a lake: 23, 30, 70%
- traveling: 23, 7, 71%
- a presentation slide: 23, 28, 71%
- a staircase: 22, 26, 77%
- a living room: 21, 14, 86%
- a cat: 21, 24, 75%
- flowers: 18, 22, 73%
- a photo studio shoot: 16, 20, 70%
- a pet: 15, 20, 75%
- a church: 13, 18, 72%
- a calendar or schedule: 13, 15, 73%
