# Device benchmark: SigLIP 2 base vision (int8)

Phone: Realme 8 5G (RMX3241), 8 GB, Android 13. Release build with ONNX Runtime 1.28.0 through the ONNX Runtime Flutter plugin, CPU only (no NNAPI or XNNPACK tried yet), 224 px pictures decoded from 320 px thumbnails of the author's first 413 photos (cycled to 1,000). Model file 90 MB (int8).

## Speed (48 pictures per setting, after a warm-up)

| Threads | Batch 1 | Batch 4 | Batch 8 |
|---|---|---|---|
| 2 | 3.0 photos/s | 3.1 | 3.1 |
| 4 | 3.1 | 3.2 | 3.2 |
| 6 | 3.3 | 3.8 | 3.9 |

Model load: 0.4 to 0.6 s. First run after load: about 0.65 s.

## Full run: 1,000 photos at 6 threads, batch 8, decoding included

- Two runs: 276 s and 280 s (3.6 photos per second). About 4.6 minutes per 1,000 photos, so a library of 10,000 photos is about 46 minutes.
- Decoding and preparing the pictures is about 10 s of that. The model is the other 97%.
- Memory: about 200 MB before loading the model, peak about 650 MB while it runs (resident set, includes the 90 MB model and ONNX Runtime's working memory).
- Battery (author observed, screen on, on battery): 99% to 97% over one benchmark run, which is the speed test above plus 1,000 photos, about 7.5 minutes. So roughly 1% to 2% per 1,000 photos in the foreground. One reading at 1% steps, so rough.

## What this says

- The Labeler is feasible on the benchmark phone as a resumable background step, but it is slow: about 4.6 minutes per 1,000 photos, CPU only, with the phone awake.
- Memory is the bigger risk: 650 MB peak is heavy for a 4 GB phone. Batch 1 and fewer threads would use less; not measured yet.
- Not measured yet: a hardware path (NNAPI, XNNPACK), a smaller batch's memory, reading real photos from the library, the phone running hot or throttled over a long scan, and an older 4 GB phone.
