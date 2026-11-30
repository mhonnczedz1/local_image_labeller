import { Tagger, l2, prepare, zeroShot } from './labeller.js';

const $ = (id) => document.getElementById(id);
const MAX_SIDE = 4096; // larger photos are scaled down by the canvas first, to keep memory sane
const SAMPLES = [
  ['samples/astronaut.jpg', 'Astronaut'],
  ['samples/coffee.jpg', 'Cup of coffee'],
  ['samples/cat.jpg', 'Cat'],
  ['samples/rocket.jpg', 'Rocket launch'],
  ['samples/temple.jpg', 'Temple'],
  ['samples/flower.jpg', 'Flower'],
];

let session, tagger, labels, text;

function setStatus(message, fraction, isError = false) {
  $('status-text').textContent = message;
  if (fraction != null) $('bar-fill').style.width = `${Math.round(fraction * 100)}%`;
  $('status').classList.toggle('error', isError);
}

async function fetchWithProgress(url, onFraction) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const total = Number(res.headers.get('content-length')) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    if (total) onFraction(got / total);
  }
  const out = new Uint8Array(got);
  let at = 0;
  for (const c of chunks) { out.set(c, at); at += c.length; }
  return out;
}

async function load() {
  try {
    ort.env.wasm.numThreads = 1; // single threaded: no special server headers needed
    // absolute: ORT loads its runtime with import(), which resolves relative paths against the bundle's own URL
    ort.env.wasm.wasmPaths = new URL('vendor/', location.href).href;
    setStatus('Loading the layers...', 0.02);
    const asset = await (await fetch('assets/content_layers.json')).json();
    tagger = new Tagger(asset);
    labels = asset.labels;
    const textBytes = await (await fetch('assets/label_text.bin')).arrayBuffer();
    text = new Float32Array(textBytes);
    if (text.length !== labels.length * 512) throw new Error('label_text.bin does not match the layers file. Re-run scripts/setup.py.');
    const model = await fetchWithProgress('assets/clip_vision_int8.onnx', (f) => setStatus(`Loading the model (about 40 MB)... ${Math.round(f * 100)}%`, 0.05 + f * 0.85));
    setStatus('Starting the model...', 0.92);
    session = await ort.InferenceSession.create(model, { executionProviders: ['wasm'] });
    setStatus('Ready. Everything runs in this tab.', 1);
    $('drop').hidden = false;
    renderSamples();
  } catch (err) {
    console.error(err);
    setStatus(`Could not start: ${err.message}. Run "python scripts/setup.py" and serve the demo folder (see the README).`, null, true);
  }
}

function renderSamples() {
  const box = $('samples');
  for (const [src, name] of SAMPLES) {
    const b = document.createElement('button');
    b.type = 'button';
    b.title = name;
    const img = new Image();
    img.src = src;
    img.alt = name;
    img.onerror = () => b.remove(); // a sample that is not installed is simply not offered
    b.appendChild(img);
    b.addEventListener('click', async () => handleBlob(await (await fetch(src)).blob()));
    box.appendChild(b);
  }
}

async function toRgba(blob) {
  const bitmap = await createImageBitmap(blob); // honours the photo's EXIF orientation
  const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  const w = Math.round(bitmap.width * scale), h = Math.round(bitmap.height * scale);
  const canvas = document.createElement('canvas');
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bitmap, 0, 0, w, h);
  bitmap.close();
  return { data: ctx.getImageData(0, 0, w, h).data, w, h };
}

async function handleBlob(blob) {
  if (!session) return;
  try {
    setStatus('Labelling...', 1);
    const t0 = performance.now();
    const { data, w, h } = await toRgba(blob);
    const input = new ort.Tensor('float32', prepare(data, w, h), [1, 3, 224, 224]);
    const t1 = performance.now();
    const out = await session.run({ pixel_values: input });
    const x = l2(out.image_embeds.data);
    const t2 = performance.now();
    const base = zeroShot(x, text, labels);
    const layered = tagger.tag(x);
    $('preview').src = URL.createObjectURL(blob);
    $('timing').textContent = `Prepared in ${Math.round(t1 - t0)} ms, model ${Math.round(t2 - t1)} ms. Nothing was uploaded.`;
    renderBase(base);
    renderLayered(layered);
    $('result').hidden = false;
    setStatus('Ready. Everything runs in this tab.', 1);
  } catch (err) {
    console.error(err);
    setStatus(`Could not read that photo (${err.message}). Try a JPEG or PNG.`, null, true);
  }
}

function row(label, valueText, fraction, badge) {
  const li = document.createElement('li');
  const name = document.createElement('span');
  name.className = 'label';
  name.textContent = label;
  if (badge) {
    const b = document.createElement('span');
    b.className = 'badge';
    b.textContent = badge;
    name.append(' ', b); // the space keeps screen readers from reading "whitenear miss"
  }
  const val = document.createElement('span');
  val.className = 'value';
  val.textContent = valueText;
  const meter = document.createElement('div');
  meter.className = 'meter';
  const fill = document.createElement('span');
  fill.style.width = `${Math.max(2, Math.min(100, fraction * 100))}%`;
  meter.appendChild(fill);
  li.append(name, val, meter);
  return li;
}

function renderBase(base) {
  const list = $('base-list');
  list.replaceChildren(...base.map((t) => row(t.label, t.cosine.toFixed(2), t.cosine / 0.4)));
}

function renderLayered(tags) {
  const list = $('layer-list');
  const docLike = tags.length <= 2 && tags.some((t) => tagger.docLike.has(t.label));
  if (!tags.length) {
    list.replaceChildren(Object.assign(document.createElement('li'), { className: 'empty', textContent: 'No label passed its cut-off.' }));
  } else {
    list.replaceChildren(...tags.map((t) => row(t.label, `${Math.round(t.p * 100)}%`, t.p, t.fired ? '' : 'near miss')));
  }
  const nearMisses = tags.filter((t) => !t.fired).length;
  $('layer-note').textContent = docLike
    ? 'This looks like a document or screenshot, so it gets at most 2 labels.'
    : nearMisses
      ? `${tags.length - nearMisses} passed their cut-off. ${nearMisses} near miss${nearMisses > 1 ? 'es were' : ' was'} added to reach 3. The number is the label's own probability.`
      : 'All of these passed their own cut-off. The number is the label\'s own probability.';
}

const drop = $('drop');
drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (e) => {
  e.preventDefault();
  drop.classList.remove('over');
  const f = e.dataTransfer.files[0];
  if (f) handleBlob(f);
});
$('file').addEventListener('change', (e) => { if (e.target.files[0]) handleBlob(e.target.files[0]); });
window.addEventListener('paste', (e) => {
  const f = [...(e.clipboardData?.files ?? [])].find((x) => x.type.startsWith('image/'));
  if (f) handleBlob(f);
});

load();
