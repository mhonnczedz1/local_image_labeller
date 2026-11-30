// Shared logic for the demo. No DOM here, so Node can run it in the parity test.
// Mirrors the Python code: labeller/clip.py (prepare), labeller/tagger.py (Tagger), labeller/zero_shot.py.

export const SIZE = 224;
export const MEAN = [0.48145466, 0.4578275, 0.40821073];
export const STD = [0.26862954, 0.26130258, 0.27577711];

// ---- Picture preparation: Pillow's bicubic resize, bit for bit ------------------------------------------------
// Pillow resamples 8 bit images separably (two passes, one per axis), with the filter widened when
// shrinking, fixed point coefficients (22 fractional bits), and rounding to 8 bits after each pass.
// Doing the same here means the browser's picture vector matches the Python one instead of drifting with
// the canvas's own resampling.

const PRECISION_BITS = 22;

function cubic(x) {
  const a = -0.5;
  x = Math.abs(x);
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
  return 0;
}

function coefficients(inSize, outSize) {
  const scale = inSize / outSize;
  const filterScale = Math.max(scale, 1);
  const support = 2 * filterScale;
  const ksize = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2); // first input index, count
  const k = new Int32Array(outSize * ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    const count = xmax - xmin;
    const w = new Float64Array(count);
    let sum = 0;
    for (let x = 0; x < count; x++) {
      w[x] = cubic((x + xmin - center + 0.5) / filterScale);
      sum += w[x];
    }
    for (let x = 0; x < count; x++) {
      const f = w[x] / sum;
      k[xx * ksize + x] = Math.trunc(f * (1 << PRECISION_BITS) + (f < 0 ? -0.5 : 0.5));
    }
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = count;
  }
  return { bounds, k, ksize };
}

const clip8 = (v) => (v < 0 ? 0 : v > 255 ? 255 : v);
const HALF = 1 << (PRECISION_BITS - 1);
const ONE = 2 ** PRECISION_BITS;

/** One resampling pass along x or y over `ch` interleaved channels (only the first 3 are kept). */
function pass(src, sw, sh, sc, axis) {
  const horizontal = axis === 'x';
  const { bounds, k, ksize } = coefficients(horizontal ? sw : sh, SIZE);
  const ow = horizontal ? SIZE : sw, oh = horizontal ? sh : SIZE;
  const out = new Uint8Array(ow * oh * 3);
  for (let y = 0; y < oh; y++) {
    for (let x = 0; x < ow; x++) {
      const o = horizontal ? x : y;
      const first = bounds[o * 2], n = bounds[o * 2 + 1];
      for (let c = 0; c < 3; c++) {
        let ss = HALF;
        for (let i = 0; i < n; i++) {
          const sx = horizontal ? first + i : x, sy = horizontal ? y : first + i;
          ss += src[(sy * sw + sx) * sc + c] * k[o * ksize + i];
        }
        out[(y * ow + x) * 3 + c] = clip8(Math.floor(ss / ONE));
      }
    }
  }
  return out;
}

/**
 * rgba: Uint8ClampedArray or Uint8Array of w*h*ch (ch = 4 from a canvas). Returns Uint8Array(224*224*3), RGB.
 * Pillow runs the horizontal pass first, except when the height shrinks by more than twice as much as the
 * width does, then the vertical pass goes first (Resample.c, "horizontal_first"). Same rule here.
 */
export function resizeBicubic(rgba, w, h, ch = 4) {
  const needX = w !== SIZE, needY = h !== SIZE;
  const verticalFirst = h - SIZE > 0 && h - SIZE > (w - SIZE) * 2;
  let src = rgba, sw = w, sh = h, sc = ch;
  const steps = verticalFirst ? ['y', 'x'] : ['x', 'y'];
  for (const axis of steps) {
    if (axis === 'x' && needX) { src = pass(src, sw, sh, sc, 'x'); sw = SIZE; sc = 3; }
    if (axis === 'y' && needY) { src = pass(src, sw, sh, sc, 'y'); sh = SIZE; sc = 3; }
  }
  if (sc === 3) return src;
  const rgb = new Uint8Array(SIZE * SIZE * 3); // already 224 by 224: only drop the alpha channel
  for (let i = 0; i < SIZE * SIZE; i++) for (let c = 0; c < 3; c++) rgb[i * 3 + c] = src[i * sc + c];
  return rgb;
}

/** The model input: Float32Array(3*224*224), channels first, CLIP mean and standard deviation. */
export function toTensorData(rgb224) {
  const out = new Float32Array(3 * SIZE * SIZE);
  for (let i = 0; i < SIZE * SIZE; i++) {
    for (let c = 0; c < 3; c++) out[c * SIZE * SIZE + i] = Math.fround((Math.fround(rgb224[i * 3 + c] / 255) - MEAN[c]) / STD[c]);
  }
  return out;
}

export function prepare(rgba, w, h, ch = 4) {
  return toTensorData(resizeBicubic(rgba, w, h, ch));
}

export function l2(v) {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  s = Math.sqrt(s) || 1;
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / s;
  return out;
}

// ---- The tagger: the layers on top of the picture vector ----------------------------------------------------

function decodeF32(b64) {
  const bin = typeof atob === 'function' ? atob(b64) : Buffer.from(b64, 'base64').toString('binary');
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

const sigmoid = (z) => 1 / (1 + Math.exp(-z));

export class Tagger {
  constructor(asset) {
    this.minLabels = asset.minLabels ?? 3;
    this.maxLabels = asset.maxLabels ?? 5;
    this.floor = asset.floor ?? 0.3;
    this.docLike = new Set(asset.docLike ?? []);
    this.labels = asset.labels;
    this.members = asset.members.map((m) => ({ label: m.label ?? m.name, cut: m.cut, bias: m.bias, w: decodeF32(m.weight) }));
  }

  /** Every label with its best member's probability and score, best first. */
  detail(x) {
    const best = new Map();
    const fired = new Set();
    for (const m of this.members) {
      let z = m.bias;
      for (let i = 0; i < m.w.length; i++) z += m.w[i] * x[i];
      const p = sigmoid(z);
      const score = p / m.cut;
      const cur = best.get(m.label);
      if (!cur || score > cur.score) best.set(m.label, { label: m.label, p, cut: m.cut, score, fired: false });
      if (p >= m.cut) fired.add(m.label);
    }
    for (const l of fired) best.get(l).fired = true;
    return [...best.values()].sort((a, b) => b.score - a.score);
  }

  tag(x) {
    const ranked = this.detail(x);
    const fired = ranked.filter((t) => t.fired);
    if (fired.some((t) => this.docLike.has(t.label))) {
      fired.sort((a, b) => (this.docLike.has(b.label) - this.docLike.has(a.label)) || b.score - a.score);
      return fired.slice(0, 2);
    }
    const out = [...fired];
    for (const t of ranked) {
      if (out.length >= this.minLabels) break;
      if (!t.fired && t.score >= this.floor) out.push(t);
    }
    return out.slice(0, this.maxLabels);
  }
}

// ---- The base column: zero-shot ranking against label text vectors -----------------------------------------

const DUP = 0.9;
const MAX_K = 5;

export function baseForm(label) {
  const words = label.toLowerCase().replace(/[^a-z0-9 ]/g, ' ').split(/\s+/).filter((w) => w && !['a', 'an', 'the'].includes(w));
  const last = words.length - 1;
  if (last >= 0 && words[last].endsWith('s') && !words[last].endsWith('ss') && words[last].length > 3) words[last] = words[last].slice(0, -1);
  return words.join(' ');
}

/** text: Float32Array(n*512), one row per label. Returns the 5 best different labels with their cosine. */
export function zeroShot(x, text, labels, dim = 512) {
  const n = labels.length;
  const sim = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    let s = 0;
    for (let i = 0; i < dim; i++) s += text[j * dim + i] * x[i];
    sim[j] = s;
  }
  const bases = labels.map(baseForm);
  const order = [...sim.keys()].sort((a, b) => sim[b] - sim[a]).slice(0, 400);
  const chosen = [];
  for (const j of order) {
    if (chosen.some((c) => bases[j] === bases[c] || dot(text, j, c, dim) > DUP)) continue;
    chosen.push(j);
    if (chosen.length === MAX_K) break;
  }
  return chosen.map((j) => ({ label: labels[j], cosine: sim[j] }));
}

function dot(text, a, b, dim) {
  let s = 0;
  for (let i = 0; i < dim; i++) s += text[a * dim + i] * text[b * dim + i];
  return s;
}
