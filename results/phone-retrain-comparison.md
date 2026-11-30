# Retraining round on the 198 phone judge photos (held out)

Old layers: the labels the phone wrote. New layers: trained on 1,399 + 997 of the author's photos and 600 stock photos, stricter cut off (80%) for selfie, smiling, looking away and posing, at three top up floors. Same judge for all (labels already judged keep their verdict; new ones were judged blind). Everyday photos only for the last three columns.

| Layers | Labels per photo | Labels visible | Everyday photos with 3+ labels | Everyday photos passing the rule | Everyday photos |
|---|---|---|---|---|---|
| old (phone) | 3.2 | 79% | 81% | 67% | 161 |
| new, floor 0.5 | 3.4 | 83% | 86% | 74% | 158 |
| new, floor 0.4 | 3.4 | 82% | 89% | 76% | 157 |
| new, floor 0.3 | 3.4 | 82% | 92% | 79% | 155 |
