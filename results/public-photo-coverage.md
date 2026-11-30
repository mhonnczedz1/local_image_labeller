# Public photo coverage (Unsplash Lite, 25,000 photos)

25000 photos. A label matches a photo when it appears in the description, the AI description, or a keyword a person wrote or an AI gave at 70% or more.

| Label list | Labels | At least 1 photo | At least 10 | At least 30 | At least 100 |
|---|---|---|---|---|---|
| recognize-anything | 4585 | 2923 | 1447 | 873 | 405 |
| Kinetics | 400 | 55 | 12 | 2 | 0 |

Labels that have 30 or more matching photos: 874. Picking photos greedily so each of them gets 30 (by text match alone, before any picture check) takes 6073 photos and fills 874 of the 874 labels.

