// Parity between the browser code (demo/labeller.js, with the real WebAssembly runtime) and the Python code.
// Usage: node tests/js/parity.mjs SPEC.json   (SPEC is written by tests/test_js_parity.py)
import { createRequire } from 'module';
import fs from 'fs';
import path from 'path';
import { Tagger, l2, resizeBicubic, toTensorData, zeroShot } from '../../demo/labeller.js';

const spec = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const root = spec.root;
const require = createRequire(import.meta.url);
const ort = require(path.join(root, 'demo/vendor/ort.wasm.min.js'));
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = path.join(root, 'demo/vendor') + '/';

const b64 = (s) => new Uint8Array(Buffer.from(s, 'base64'));
const f32 = (s) => { const u = b64(s); return new Float32Array(u.buffer, u.byteOffset, u.byteLength / 4); };

const asset = JSON.parse(fs.readFileSync(path.join(root, 'model/content_layers.json'), 'utf8'));
const tagger = new Tagger(asset);
const textBytes = fs.readFileSync(path.join(root, 'demo/assets/label_text.bin'));
const text = new Float32Array(textBytes.buffer, textBytes.byteOffset, textBytes.byteLength / 4);
const session = await ort.InferenceSession.create(fs.readFileSync(path.join(root, 'demo/assets/clip_vision_int8.onnx')), { executionProviders: ['wasm'] });

let failures = 0;
const jaccards = [];
const check = (ok, msg) => { if (!ok) { failures++; console.log('FAIL', msg); } };

for (const [n, im] of spec.images.entries()) {
  const rgb = b64(im.rgb);
  const rgba = new Uint8Array(im.w * im.h * 4);
  for (let i = 0; i < im.w * im.h; i++) { rgba.set(rgb.subarray(i * 3, i * 3 + 3), i * 4); rgba[i * 4 + 3] = 255; }

  const resized = resizeBicubic(rgba, im.w, im.h);
  const want = b64(im.resized);
  let diff = 0, maxDiff = 0;
  for (let i = 0; i < want.length; i++) { const d = Math.abs(resized[i] - want[i]); if (d) diff++; if (d > maxDiff) maxDiff = d; }
  check(diff === 0, `image ${n} (${im.w}x${im.h}): resize differs from Pillow in ${diff} of ${want.length} values (max ${maxDiff})`);

  const tensor = toTensorData(resized);
  const wantTensor = f32(im.tensor);
  let tmax = 0;
  for (let i = 0; i < tensor.length; i++) tmax = Math.max(tmax, Math.abs(tensor[i] - wantTensor[i]));
  check(tmax < 1e-5, `image ${n}: tensor max difference ${tmax}`);

  // 1. The logic, on the very same vector: must agree exactly.
  const pyX = Float64Array.from(f32(im.vector));
  const logicTags = tagger.tag(pyX).map((t) => t.label);
  check(JSON.stringify(logicTags) === JSON.stringify(im.tags), `image ${n}: tagger on the Python vector ${JSON.stringify(logicTags)} vs Python ${JSON.stringify(im.tags)}`);
  const logicBase = zeroShot(f32(im.vector), text, asset.labels).map((t) => t.label);
  check(JSON.stringify(logicBase) === JSON.stringify(im.base), `image ${n}: base on the Python vector ${JSON.stringify(logicBase)} vs Python ${JSON.stringify(im.base)}`);

  // 2. End to end: the WebAssembly runtime computes its own vector. The int8 kernels differ slightly from the
  //    native ones, so the vector is close (cosine) but not identical, and borderline labels can flip.
  const out = await session.run({ pixel_values: new ort.Tensor('float32', tensor, [1, 3, 224, 224]) });
  const x = l2(out.image_embeds.data);
  const wantX = f32(im.vector);
  let cos = 0;
  for (let i = 0; i < 512; i++) cos += x[i] * wantX[i];
  check(cos > 0.995, `image ${n}: vector cosine with Python ${cos}`);
  const tags = tagger.tag(x).map((t) => t.label);
  const a = new Set(tags), b = new Set(im.tags);
  const jac = [...a].filter((l) => b.has(l)).length / new Set([...a, ...b]).size;
  if (im.kind === 'photo') jaccards.push(jac);
  console.log(`${im.kind} ${n} ${im.w}x${im.h}: resize exact=${diff === 0}, tensor max diff ${tmax.toExponential(1)}, vector cosine ${cos.toFixed(5)}, label overlap ${jac.toFixed(2)}, tags ${tags.join(', ')}`);
}
const mean = jaccards.reduce((s, v) => s + v, 0) / Math.max(jaccards.length, 1);
console.log(`MEAN_PHOTO_LABEL_OVERLAP ${mean.toFixed(3)}`);
check(mean >= 0.6, `mean label overlap on real photos ${mean}`);
process.exit(failures ? 1 : 0);
