# Local Image Labeller

Project type: external (public showcase project). Use public domains only (`pypi.org`, `huggingface.co`, `registry.npmjs.org`, `github.com`). Never use private or internal corporate domains.

A standalone case study: how a tiny on-device model (TinyCLIP 39M, frozen) plus one small learned layer per label gives 3 to 5 reliable labels per photo. The story is the product. The training scripts, the resulting layers and a local side-by-side demo back it up.

## Read first

1. `README.md`: the pitch and the results.
2. `docs/PLAN.md`: spec, plan and tracker in one document.
3. `docs/story/`: the narrative, one chapter per turning point.

## Rules

- This project does not depend on any other project and does not mention the app it came from. Keep it that way.
- No private data in the repo: no photos, thumbnails, answer keys, run folders or names. Numbers and rates only.
- The base model file is never committed. `scripts/setup.py` downloads it from huggingface.co.
- Update the tracker in `docs/PLAN.md` as items complete. Commit the tracker with the related changes when a milestone completes.
- Do not add dependencies that are not in `docs/PLAN.md`. Propose them in the plan first.

## Writing style

Avoid em dashes and en dashes in docs and UI copy. Use commas, periods, parentheses or colons.
