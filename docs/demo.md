# The demo

A small web app that labels your own photo twice, side by side, so you can see what the added layers change. It runs on your machine: the page, the model and the labelling all stay local.

## Run it

```
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/setup.py       # downloads the base model (85 MB) and the browser runtime, prepares the demo
.venv/bin/python scripts/serve.py       # serves http://127.0.0.1:8000/ and opens it
```

Then drop a photo on the page, choose one, paste one, or click a sample.

## What you see

| Column | What it does |
|---|---|
| **Base model alone** | Zero-shot. Ranks the same 229 labels by how well each matches the photo (cosine between the photo vector and the label's text vector) and shows the top 5 different ones. Always 5, fit or not. The number is a match score, not a probability |
| **With the added layers** | One small layer per label, each with its own cut-off. Shows the labels that pass, topped up to 3 with near misses (marked), at most 5. Document like photos get at most 2. The number is the label's own probability |

Both columns come from one pass of the picture model, so they differ only in what is done with the 512 numbers. That is the project in one screen.

## What to expect

- The comparison uses the 229 shipped labels for both columns, which is fair but flatters the base model compared with the open vocabulary test in [chapter 3](story/03-zero-shot.md) (5,081 labels, where only the first label or two were reliable). With 229 labels chosen for phone photos the base column is often reasonable; the layered column's advantage is calibration: it says how sure it is, drops labels that do not fit, and can say "near miss".
- The labels are those a phone library needs (people, selfies, receipts, vehicles, places, clothing), so a photo of a coffee cup or an astronaut gets the nearest available labels, not exact ones. See the samples.
- Small differences between the browser and the Python CLI are normal. The int8 model uses different kernels in WebAssembly and in native ONNX Runtime, so the vectors agree to a cosine of about 0.998, and a borderline label can flip. On the six sample photos 92% of labels agreed.

## How it stays faithful to the Python code

The browser code in [`demo/labeller.js`](../demo/labeller.js) mirrors the Python:

- **Picture preparation** reimplements Pillow's bicubic resize bit for bit, including the rule that Pillow runs the vertical pass first when the height shrinks by more than twice as much as the width. A canvas resize would drift from the vectors the layers were trained on.
- **The tagger and the base ranking** are line-for-line ports of `labeller/tagger.py` and `labeller/zero_shot.py`.

[`tests/test_js_parity.py`](../tests/test_js_parity.py) checks all three with the real WebAssembly runtime in Node: resize identical to Pillow on 13 images (7 synthetic sizes covering both pass orders, and the 6 samples), tagger and base ranking identical when given the same vector, and end to end label agreement on the samples.

## Checked in a browser

The page was exercised in Chrome (through Playwright): it loads the layers and the 40 MB model and starts the WebAssembly runtime with no console errors, labels all six samples and uploaded files, honours EXIF rotation (a rotated JPEG came out upright), handles a 5000 by 3400 photo (the canvas scales anything above 4096 px first; about 0.6 s to prepare), and shows near misses with their badge. Labelling takes about 0.6 to 0.8 s per photo on a laptop, single threaded. The browser's labels for the cat sample (animal, cat, pet) match the CLI's.

![The cat sample](images/demo-cat.png)

![The coffee sample, with a near miss](images/demo-coffee.png)

The cup of coffee shows the labeller's limits honestly: the label list is built for phone photos and has no "coffee cup", so it offers "one person" and "close up", with "white" as a near miss.

## Known gaps

- HEIC photos are not supported by browsers. Convert to JPEG first.
