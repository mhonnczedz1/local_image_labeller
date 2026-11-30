
# Learned layers on a "best 4" answer key: TinyCLIP 39M, Unsplash plus the author's photos

2998 Unsplash photos labeled by Haiku (3 to 5 labels each from candidate lists) plus 1912 of the author's photos labeled earlier by Sonnet from the 221 phrase list. 1756 different labels appear; 262 have at least 15 examples. One learned layer per label on the TinyCLIP 39M picture vector, cut off picked inside the training part of a 5 fold cross validation to be right at least 70% of the time. A label qualifies when its kept labels really are right at least 70% of the time on photos that did not pick the cut off. The answer key is one labeler's picks, so precisions are lower bounds.

| Examples needed | Labels tried | Labels that qualify | Precision of kept labels | Kept labels per photo, all photos | Photos with 3 or more, all | Kept per photo, author photos | author photos with 3 or more | Everyday author photos (3+ in the key) with 3 or more |
|---|---|---|---|---|---|---|---|---|
| 15 | 262 | 61 | 72% | 0.8 | 5% | 1.3 | 11% | 17% |
| 30 | 121 | 30 | 72% | 0.7 | 3% | 1.2 | 8% | 13% |
| 60 | 55 | 15 | 72% | 0.5 | 2% | 1.1 | 6% | 10% |

Qualifying labels (61), by number of examples:

- a person alone: 518, 71%
- a selfie: 325, 72%
- wearing sunglasses: 214, 71%
- green: 180, 71%
- dog: 161, 72%
- a receipt: 158, 73%
- a group selfie: 147, 71%
- a tourist landmark: 112, 71%
- a motorcycle: 102, 71%
- pink: 95, 72%
- wildlife: 81, 75%
- winter: 76, 72%
- a restaurant: 64, 70%
- sand: 61, 72%
- purple: 60, 72%
- star: 56, 71%
- wave: 49, 75%
- desert: 48, 72%
- a payment or bank screenshot: 46, 73%
- canyon: 44, 72%
- man: 43, 70%
- cat: 38, 70%
- a park: 33, 70%
- a school paper: 33, 78%
- river: 33, 80%
- a car: 32, 72%
- a waterfall: 32, 75%
- horse: 32, 75%
- wearing a helmet: 32, 73%
- palm tree: 31, 76%
- rose: 27, 75%
- a parking lot: 25, 72%
- wind turbine: 25, 76%
- a classroom: 24, 72%
- crowd: 24, 74%
- a lake: 23, 78%
- a mountain: 23, 74%
- galaxy: 23, 72%
- tabby: 23, 75%
- a staircase: 22, 75%
- flock: 22, 83%
- a cat: 21, 78%
- a living room: 21, 72%
- deer: 21, 75%
- herd: 21, 82%
- jellyfish: 21, 72%
- french bulldog: 20, 72%
- storm cloud: 20, 82%
- pot: 19, 70%
- umbrella: 19, 75%
- lizard: 18, 71%
- protest: 18, 73%
- sunflower: 18, 73%
- flamingo: 17, 74%
- owl: 17, 79%
- parrot: 17, 71%
- a photo studio shoot: 16, 71%
- aurora: 16, 73%
- a pet: 15, 78%
- smoke: 15, 71%
- space: 15, 71%
