# Export of the content layers and the picture model (final, after the retraining round)

- Labels shipped: 229 (from 305 trained layers, merged, 19 too broad labels skipped)
- Content layer file: 0.87 MB
- Picture model, TinyCLIP 39M picture half, int8: 39.8 MB (the combined file is 84.7 MB; SigLIP 2 is 94.6 MB)
- Documents layer on TinyCLIP 39M vectors, on the author's reviewed photos, 5 fold cross validation repeated with 5 seeds: precision 81%, recall 89% (SigLIP 2: 80% and 93%; minimum 70% precision)
