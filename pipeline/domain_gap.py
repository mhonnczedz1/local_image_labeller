"""Chapter 5 follow-up: is the base model less reliable on messy phone photos than on clean public photos?

A like for like test of the hypothesis. The same zero-shot labelling (base model alone, top 5 different labels
from the same label list) is run on two sets of photos, and the same blind judge says which labels are clearly
visible. Nothing is trained.

  make   Sample N photos from each of two folders, skip document like photos, copy every photo to a neutral
         file (same size, same encoding, neutral name, shuffled order) so neither the model nor the judge can
         tell the sets apart, label them zero-shot, score their sharpness and brightness, and write blind
         judge batches.
  score  Read the judge's answers and report, per set: the share of labels judged visible (with a bootstrap
         interval over photos), the difference between the sets, the picture quality of each set, and the
         share visible by sharpness band, so image quality can be told apart from subject matter.

Usage:
  python -m pipeline.domain_gap make  --a PHONE_DIR --b PUBLIC_DIR --labels LABELS.txt --work WORK_DIR
                                      [--names phone,public] [--exclude-labels ADDED.txt] [--n 150] [--seed 3]
  python -m pipeline.domain_gap score --work WORK_DIR --judged WORK_DIR/judge/result-*.json --out results/domain-gap.md

Photos and the work folder stay outside the repository. The judge instruction is the one in judge_batches.py.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from labeller.zero_shot import base_form, pick

LONG_SIDE = 360
# labels (of the shipped layers) that mean "there are people in this photo"; used for the subject split
PEOPLE_LABELS = {"selfie", "one person", "two people", "three people", "group photo", "group selfie", "a family", "a child", "child",
                 "woman", "portrait", "face close up", "mirror selfie", "solo", "hugging", "posing", "smiling", "looking at the camera",
                 "using a phone", "taking a photo"}
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


# ---- picture quality ------------------------------------------------------------------------------------------

def sharpness(img: Image.Image) -> float:
    """Variance of the Laplacian of a 256 by 256 grey copy: higher is sharper. Comparable across photo sizes."""
    g = np.asarray(img.convert("L").resize((256, 256), Image.BICUBIC), dtype=np.float64)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def brightness(img: Image.Image) -> float:
    return float(np.asarray(img.convert("L"), dtype=np.float64).mean())


def neutral_copy(src: Path, dst: Path) -> Image.Image:
    """The photo with its long side at LONG_SIDE (never enlarged), upright, saved as the same kind of JPEG."""
    img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    scale = LONG_SIDE / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    img.save(dst, quality=90)
    return Image.open(dst).convert("RGB")


# ---- make -----------------------------------------------------------------------------------------------------

def make(a: argparse.Namespace) -> None:
    from labeller.clip import TinyClip
    from labeller.model_files import LAYERS
    from labeller.tagger import Tagger

    names = a.names.split(",")
    work = Path(a.work)
    photos = work / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    labels = [l.strip() for l in Path(a.labels).read_text().splitlines() if l.strip()]
    if a.exclude_labels:
        drop = {l.strip() for l in Path(a.exclude_labels).read_text().splitlines() if l.strip()}
        labels = [l for l in labels if l not in drop]
    model, tagger = TinyClip(), Tagger.load(LAYERS)
    text = model.label_vectors(labels).astype(np.float32)
    bases = [base_form(l) for l in labels]

    rnd = random.Random(a.seed)
    chosen = []  # (set name, source path)
    stats: dict[str, dict[str, int]] = {}
    for name, folder in zip(names, (a.a, a.b)):
        files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTS and not p.name.startswith("."))
        rnd.shuffle(files)
        kept, skipped = 0, 0
        stats[name] = {"kept": 0, "document_like_skipped": 0}
        for src in files:
            if kept == a.n:
                break
            tmp = work / "tmp.jpg"
            img = neutral_copy(src, tmp)
            x = model.images([img])[0]
            if any(t.label in tagger.doc_like for t in tagger.tag(x.astype(np.float64)) if t.fired):
                skipped += 1  # document like: receipt, screenshot, slide...
                continue
            chosen.append((name, src, tmp.read_bytes(), img))
            kept += 1
        stats[name] = {"kept": kept, "document_like_skipped": skipped}
        print(f"{name}: {kept} photos kept, {skipped} document like photos skipped")
    (work / "tmp.jpg").unlink(missing_ok=True)

    rnd.shuffle(chosen)
    key, lines = {}, []
    for i, (name, src, data, img) in enumerate(chosen):
        pid = f"p{i + 1:03d}"
        path = photos / f"{pid}.jpg"
        path.write_bytes(data)
        x = model.images([img])[0]
        sim = text @ x
        idx = pick(sim, text, bases)
        key[pid] = {"set": name, "sharp": sharpness(img), "bright": brightness(img),
                    "labels": [labels[j] for j in idx], "cosine": [float(sim[j]) for j in idx]}
        shuffled = [labels[j] for j in idx]
        rnd.shuffle(shuffled)
        lines.append(f"{pid} {path} | " + "; ".join(shuffled))
    (work / "judge").mkdir(exist_ok=True)
    for b in range(0, len(lines), 50):
        (work / "judge" / f"batch-{b // 50 + 1}.txt").write_text("\n".join(lines[b : b + 50]) + "\n")
    (work / "key.json").write_text(json.dumps(key))
    (work / "stats.json").write_text(json.dumps(stats))
    (work / "sets.json").write_text(json.dumps(names))  # the order the report uses: first set minus second
    print(f"{len(lines)} photos in {(len(lines) + 49) // 50} blind batches under {work / 'judge'}")


# ---- score ----------------------------------------------------------------------------------------------------

def norm(label: str) -> str:
    return " ".join(label.lower().split())


def photo_rows(key: dict, judged: dict[str, set[str]]) -> list[dict]:
    rows = []
    for pid, k in key.items():
        if pid not in judged:
            continue
        hits = [int(norm(l) in judged[pid]) for l in k["labels"]]
        rows.append({"id": pid, "set": k["set"], "sharp": k["sharp"], "bright": k["bright"], "hits": hits})
    return rows


def share(rows: list[dict]) -> float:
    n = sum(len(r["hits"]) for r in rows)
    return sum(sum(r["hits"]) for r in rows) / n if n else float("nan")


def bootstrap(rows_a: list[dict], rows_b: list[dict], reps: int = 4000, seed: int = 5):
    """95% intervals over photos for each set's share and for their difference (a minus b)."""
    rng = np.random.default_rng(seed)
    sa, sb, d = [], [], []
    for _ in range(reps):
        ra = [rows_a[i] for i in rng.integers(0, len(rows_a), len(rows_a))]
        rb = [rows_b[i] for i in rng.integers(0, len(rows_b), len(rows_b))]
        sa.append(share(ra)); sb.append(share(rb)); d.append(sa[-1] - sb[-1])
    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return ci(sa), ci(sb), ci(d)


def people_flags(work: Path, key: dict) -> dict[str, bool] | None:
    """True for photos where a people label of the shipped layers fires. None when the model is not set up."""
    from labeller.model_files import LAYERS, PICTURE_HALF

    if not PICTURE_HALF.exists():
        return None
    from labeller.clip import PictureEncoder
    from labeller.tagger import Tagger

    enc, tagger = PictureEncoder(), Tagger.load(LAYERS)
    out = {}
    for pid in key:
        x = enc.images([work / "photos" / f"{pid}.jpg"])[0].astype(np.float64)
        out[pid] = bool({t.label for t in tagger.detail(x) if t.fired} & PEOPLE_LABELS)
    return out


def subject_table(key: dict, judged: dict[str, set[str]], flags: dict[str, bool], sets: list[str]) -> list[str]:
    rows = photo_rows(key, judged)
    out = ["", "By subject (exploratory, decided after seeing the first results; the people flag comes from the shipped layers, which were trained on phone photos):", "",
           "| Subject | " + " | ".join(f"{s} (photos, visible, first label)" for s in sets) + " |", "|---|" + "---|" * len(sets)]
    for name, want in (("people in the photo", True), ("no people", False)):
        cells = []
        for s in sets:
            r = [x for x in rows if x["set"] == s and flags.get(x["id"]) == want]
            first = np.mean([x["hits"][0] for x in r]) if r else float("nan")
            cells.append(f"{len(r)}, {share(r) * 100:.0f}%, {first * 100:.0f}%" if r else "0, n/a, n/a")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return out


def summarise(key: dict, judged: dict[str, set[str]], sets: tuple[str, str] | None = None, flags: dict[str, bool] | None = None, stats: dict | None = None) -> str:
    rows = photo_rows(key, judged)
    sets = list(sets or dict.fromkeys(k["set"] for k in key.values()))
    by = {s: [r for r in rows if r["set"] == s] for s in sets}
    a, b = sets[0], sets[1]
    ci_a, ci_b, ci_d = bootstrap(by[a], by[b])
    pct = lambda x: f"{x * 100:.0f}%"
    out = [f"{len(rows)} judged photos ({', '.join(f'{len(by[s])} {s}' for s in sets)}). Same zero-shot labelling, same label list, same blind judge.", "",
           "| Set | Photos | Labels checked | Labels judged visible | 95% interval | Median sharpness | Median brightness |", "|---|---|---|---|---|---|---|"]
    for s, ci in ((a, ci_a), (b, ci_b)):
        r = by[s]
        out.append(f"| {s} | {len(r)} | {sum(len(x['hits']) for x in r)} | {pct(share(r))} | {pct(ci[0])} to {pct(ci[1])} "
                   f"| {np.median([x['sharp'] for x in r]):.0f} | {np.median([x['bright'] for x in r]):.0f} |")
    diff = share(by[a]) - share(by[b])
    out += ["", f"Difference ({a} minus {b}): {diff * 100:+.0f} points, 95% interval {ci_d[0] * 100:+.0f} to {ci_d[1] * 100:+.0f}.", "",
            "By position in the photo's list (position 1 is the strongest match):", "", f"| Set | 1 | 2 | 3 | 4 | 5 |", "|---|---|---|---|---|---|"]
    for s in sets:
        cols = []
        for pos in range(5):
            h = [r["hits"][pos] for r in by[s] if len(r["hits"]) > pos]
            cols.append(pct(sum(h) / len(h)) if h else "")
        out.append(f"| {s} | " + " | ".join(cols) + " |")
    cuts = np.percentile([r["sharp"] for r in rows], [33.3, 66.7])
    band = lambda r: 0 if r["sharp"] < cuts[0] else (1 if r["sharp"] < cuts[1] else 2)
    out += ["", "By sharpness band (bands cut over all photos pooled, so the same photo quality is compared across sets):", "",
            "| Sharpness band | " + " | ".join(f"{s} (photos, visible)" for s in sets) + " |", "|---|" + "---|" * len(sets)]
    for bi, name in enumerate(("lowest third", "middle third", "highest third")):
        cells = []
        for s in sets:
            r = [x for x in by[s] if band(x) == bi]
            cells.append(f"{len(r)}, {pct(share(r))}" if r else "0, n/a")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    dark = lambda r: r["bright"] < 70
    out += ["", "Low light (mean brightness under 70 of 255): " + "; ".join(
        f"{s} {sum(dark(r) for r in by[s])} photos, " + (pct(share([r for r in by[s] if dark(r)])) if any(dark(r) for r in by[s]) else "n/a") + " visible" for s in sets) + "."]
    if flags:
        out += subject_table(key, judged, flags, sets)
    if stats:
        out += ["", "Document like photos (receipts, screenshots, slides) skipped while sampling, per photo kept: " + "; ".join(
            f"{s} {stats[s]['document_like_skipped']} skipped for {stats[s]['kept']} kept" for s in sets if s in stats) + "."]
    return "\n".join(out) + "\n"


def score(a: argparse.Namespace) -> None:
    key = json.loads((Path(a.work) / "key.json").read_text())
    judged: dict[str, set[str]] = {}
    for f in sorted(Path(x) for x in glob.glob(a.judged)):
        for pid, v in json.loads(f.read_text()).items():
            judged[pid] = {norm(l) for l in v}
    work = Path(a.work)
    stats = json.loads((work / "stats.json").read_text()) if (work / "stats.json").exists() else None
    text = summarise(key, judged, tuple(json.loads((work / "sets.json").read_text())), people_flags(work, key), stats)
    print(text)
    if a.out:
        Path(a.out).write_text("# Is the base model less reliable on phone photos than on clean photos?\n\n" + text)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--a", required=True); m.add_argument("--b", required=True)
    m.add_argument("--names", default="phone,public"); m.add_argument("--labels", required=True)
    m.add_argument("--exclude-labels"); m.add_argument("--work", required=True)
    m.add_argument("--n", type=int, default=150); m.add_argument("--seed", type=int, default=3)
    s = sub.add_parser("score")
    s.add_argument("--work", required=True); s.add_argument("--judged", required=True); s.add_argument("--out")
    a = ap.parse_args()
    make(a) if a.cmd == "make" else score(a)


if __name__ == "__main__":
    main()
