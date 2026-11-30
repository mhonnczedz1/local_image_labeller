# Small models for Documents
Documents folder, probe on each model's picture vector, scored on the photos the author changed or confirmed (193 of 413; 55 are documents) by 5 fold cross validation repeated with 5 seeds. The minimum is 70% precision. Speed is this Mac, one image at a time (SigLIP's number is the phone's, for scale: 260 ms).

| Model | File size | Vector | Precision | Recall | Precision at 85% recall | ms per image (Mac) |
|---|---|---|---|---|---|---|
| SigLIP 2 base int8 (the first candidate) | 94.6 MB | 768 | 80% | 93% | 82% | 260 |
| TinyCLIP 8M, int8 | 24.3 MB | 512 | 82% | 92% | 86% | 13 |
| TinyCLIP 8M, fp32 | 94.1 MB | 512 | 83% | 93% | 83% | 22 |
| MobileNetV4 small, int8 | 3.9 MB | 1000 | 71% | 94% | 77% | 10 |
| MobileNetV4 small, fp32 | 15.1 MB | 1000 | 75% | 95% | 82% | 4 |
| MobileNetV3 small, fp32 | 10.2 MB | 1000 | 79% | 91% | 86% | 3 |
