# Local Image Labeller: spec, plan and tracker

Status: approved, in progress. One document for the spec, the plan and the tracker.

## Spec

### What this is
A standalone showcase of one piece of engineering: getting 3 to 5 reliable labels per photo from a small model that runs on a phone, without fine-tuning it. A frozen TinyCLIP 39M (about 40 MB as int8) turns a photo into 512 numbers. On top of that sit 305 small learned layers, one per label. Each layer is a weight vector, a bias and a cut-off. The result is 229 labels after merging near duplicates.

The deliverable is a case study, not a rebuild:
- **The narrative** (README and `docs/story/`): the goal, what failed, the turning point, the numbers, the lessons.
- **The training scripts**, adapted from the real ones, annotated against the chapter they belong to.
- **The resulting model**: `model/content_layers.json`, plus a setup script that fetches the public base model.
- **A local demo**: a small web app, run on your own machine, that labels a photo twice, side by side: the base model alone, and the base model with the added layers.

### Positioning
Stands alone. It does not require or mention the project it came from. The only external pieces are public: the base model on huggingface.co and onnxruntime-web on npm.

### The goal and the bars
- Quality bar: at least 70% of the labels kept for a photo are visibly correct.
- Count bar: at least 85% of everyday photos get 3 or more labels.
- Photo pass rule: a photo passes if it has 3 or more labels and at least two thirds are correct. Documents and screenshots get 1 or 2 labels and are not counted.

### What the project does not include
- No training photos, thumbnails, answer keys or run folders. The training data was a private phone library plus a stock-photo dataset whose terms bar redistribution. The scripts document the input format so you can run them on your own photos.
- No fine-tuning of the base model, and no cloud calls at labelling time.

### Provenance note (read before publishing)
The shipped layers were trained on a private photo library plus 600 stock photos (a dataset whose terms bar redistributing the data; whether shipping weights trained on it is covered was never confirmed with the provider). The repo is local only. Decide before any push.

### Acceptance criteria
- AC-1: `README.md` states the goal, the bars and the end result with the real numbers, with no private data.
- AC-2: each story chapter ties to the script that produced the numbers and to a file in `results/`.
- AC-3: `scripts/setup.py` downloads and prepares everything the CLI and demo need, from public sources only, and is safe to re-run.
- AC-4: the Python tagger and the browser tagger give the same labels for the same picture vector (parity test).
- AC-5: the demo shows two columns, base and with layers, computed from the same photo, fully in the browser after the files load, with no network call for the photo.
- AC-6: the training scripts run end to end on a synthetic dataset in the tests (train, export, tag), so they are known to work.
- AC-7: no file in the repo matches the private-data rules (checked by a test).

## Plan

### Layout
| Path | What |
|---|---|
| `README.md` | The pitch, the demo, the results |
| `docs/story/` | One chapter per turning point |
| `pipeline/` | Training and evaluation scripts |
| `labeller/` | Python runtime: embedder, tagger, CLI |
| `model/content_layers.json` | The learned layers (committed) |
| `demo/` | The local web app |
| `results/` | Score summaries, numbers only |
| `scripts/setup.py` | Fetches the base model and builds the demo assets |
| `tests/` | Smoke, parity and privacy tests |

### Design choices
- **Base column of the demo.** Zero-shot: rank the same 229 labels by the match between the photo vector and each label's text vector ("a photo of X"), show the top 5. Same label set for both columns so the comparison is fair. The text half of the model is not needed in the browser: `setup.py` precomputes the 229 text vectors (about 0.5 MB).
- **Layered column.** The tagger exactly as shipped: per layer `p = sigmoid(bias + w . x)`, fires at `p >= cut`, merged labels fire when any member fires, documents get 1 or 2, others topped up to 3 (floor 0.3) and capped at 5.
- **Picture preparation.** Squash resize to 224 by 224 with bicubic (PIL style), CLIP mean and standard deviation. The browser implements the same resize so labels match the Python ones.
- **Serving.** A static page served by `python3 -m http.server`, single threaded WASM, so no special headers are needed.
- **Dependencies.** Python: numpy, onnx, onnxruntime, pillow, tokenizers, huggingface_hub, scikit-learn, joblib, pytest. Browser: onnxruntime-web (downloaded by setup from registry.npmjs.org, git-ignored).

## Tracker

Commits are made at the end of each milestone, with the tracker ticked in the same commit.

- [x] M1 Scaffold: project rules, license, ignore rules, this document
- [x] M2 Story foundations: README draft, chapter 1 (the goal and the bars), the evaluation method
- [x] M3 The baseline: zero-shot embedder script, chapter 2 (what zero-shot can do), results
- [x] M4 The answer key problem: layer training script, chapter 3 (pick the best 4 against yes or no for every candidate), results
- [x] M5 Own photos and the top-up rule: chapter 4, tagger reference, evaluation script, results
- [x] M6 Export and the model: merge and export script, `model/content_layers.json`, `scripts/setup.py`, chapter 5
- [x] M7 CLI: `labeller` package with `--compare`, parity and smoke tests
- [x] M8 Web demo: side-by-side labelling in the browser, parity test against Python (verified in Node with the real WebAssembly runtime and in Chrome through Playwright, see `docs/demo.md`)
- [x] M9 The phone run and the retraining round: chapter 6, lessons and open items
- [x] M10 Polish: README with screenshots, final checks, privacy test green
- [x] M11 Domain gap test (added after publishing): zero-shot base model on 150 phone against 150 public photos, same labels, same blind judge. Result: 19% against 39% of labels visible; not explained by sharpness, brightness or people in the photo (`pipeline/domain_gap.py`, `results/domain-gap.md`, chapter 5)

## Acceptance check (final)

| AC | How it was checked | Result |
|---|---|---|
| AC-1 README states goal, bars and result with real numbers, no private data | Read against `results/`; privacy test | Met |
| AC-2 Each chapter ties to a script and a results file | Links in each chapter | Met |
| AC-3 `scripts/setup.py` fetches and prepares everything, public sources only, re-runnable | Run twice; fresh clone check | Met |
| AC-4 Python and browser taggers agree | `tests/test_js_parity.py` with the real WebAssembly runtime: resize identical to Pillow on 13 images, same labels from the same vector, 92% label agreement end to end on the six sample photos (the int8 kernels differ slightly between runtimes) | Met, with that stated difference |
| AC-5 Demo shows two columns from the same photo, fully in the browser | Exercised in Chrome via Playwright: samples, file upload, EXIF rotation, a 5000 by 3400 photo, near misses, no console errors; screenshots in `docs/images/` | Met |
| AC-6 Training scripts run end to end on a synthetic dataset | `tests/test_layers.py`, `tests/test_export.py` | Met |
| AC-7 No private data in the repository | `tests/test_privacy.py` | Met |
