"use strict";

const MODEL_URL = "./catgan_v4.onnx";
const Z_DIM = 128;
const IMG_SIZE = 128;

const PRESETS = {
  balanced: { psiPose: 0.75, psiColor: 1.10, cutoff: 6 },
  clean: { psiPose: 0.55, psiColor: 0.90, cutoff: 6 },
  diverse: { psiPose: 0.95, psiColor: 1.30, cutoff: 5 },
};

const els = {
  layout: document.getElementById("layout-select"),
  seed: document.getElementById("seed-input"),
  randomize: document.getElementById("randomize-seed"),
  psiPose: document.getElementById("psi-pose"),
  psiPoseVal: document.getElementById("psi-pose-val"),
  psiColor: document.getElementById("psi-color"),
  psiColorVal: document.getElementById("psi-color-val"),
  cutoff: document.getElementById("cutoff-slider"),
  cutoffVal: document.getElementById("cutoff-val"),
  generateBtn: document.getElementById("generate-btn"),
  downloadBtn: document.getElementById("download-btn"),
  canvas: document.getElementById("output-canvas"),
  loader: document.getElementById("loader"),
  loaderText: document.getElementById("loader-text"),
  loaderProgress: document.getElementById("loader-progress"),
  status: document.getElementById("status-text"),
};

let session = null;
let activeBackend = "wasm";
let isGenerating = false;

/** Deterministic PRNG (Mulberry32) so any seed reproduces identical cats. */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Generate standard normal N(0, 1) Float32Array via Box-Muller transform. */
function randnFloat32(count, rng) {
  const out = new Float32Array(count);
  for (let i = 0; i < count; i += 2) {
    let u1 = rng();
    const u2 = rng();
    if (u1 < 1e-7) u1 = 1e-7;
    const r = Math.sqrt(-2.0 * Math.log(u1));
    const theta = 2.0 * Math.PI * u2;
    out[i] = r * Math.cos(theta);
    if (i + 1 < count) {
      out[i + 1] = r * Math.sin(theta);
    }
  }
  return out;
}

async function fetchModelWithProgress(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch model (${response.status} ${response.statusText})`);
  }

  const total = Number(response.headers.get("content-length") || 0);
  if (!response.body || !total) {
    return new Uint8Array(await response.arrayBuffer());
  }

  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const pct = Math.min(100, Math.round((loaded / total) * 100));
    els.loaderProgress.value = pct;
    els.loaderText.textContent = `Downloading CatGAN v4 ONNX model… ${(loaded / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB (${pct}%)`;
  }

  const buffer = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    buffer.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return buffer;
}

async function initModel() {
  try {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
    ort.env.wasm.numThreads = self.crossOriginIsolated
      ? Math.min(4, navigator.hardwareConcurrency || 2)
      : 1;

    const modelBytes = await fetchModelWithProgress(MODEL_URL);
    els.loaderText.textContent = "Compiling StyleGAN2 graph…";
    els.loaderProgress.removeAttribute("value");

    if (navigator.gpu) {
      try {
        session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ["webgpu"],
        });
        activeBackend = "WebGPU";
      } catch {
        session = null;
      }
    }

    if (!session) {
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"],
      });
      activeBackend = "WebAssembly (CPU)";
    }

    els.loader.hidden = true;
    els.canvas.hidden = false;
    els.generateBtn.disabled = false;
    els.generateBtn.textContent = "✨ Generate Cats";
    els.downloadBtn.disabled = false;

    // Render initial deterministic 3x3 showcase immediately
    await generate({ forceFixedSeed: true });
  } catch (err) {
    console.error(err);
    els.loaderText.textContent = `Error loading model: ${err.message}`;
    els.status.textContent = `Failed to initialize: ${err.message}`;
  }
}

function renderBatchToCanvas(allPixels, numCats, cols) {
  const ctx = els.canvas.getContext("2d");

  if (numCats === 1) {
    const displaySize = 512;
    const offscreen = document.createElement("canvas");
    offscreen.width = IMG_SIZE;
    offscreen.height = IMG_SIZE;
    const octx = offscreen.getContext("2d");
    const imgData = octx.createImageData(IMG_SIZE, IMG_SIZE);
    writeSingleImage(allPixels, 0, imgData.data);
    octx.putImageData(imgData, 0, 0);

    els.canvas.width = displaySize;
    els.canvas.height = displaySize;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(offscreen, 0, 0, displaySize, displaySize);
    return;
  }

  const pad = 4;
  const rows = Math.ceil(numCats / cols);
  const width = cols * IMG_SIZE + (cols + 1) * pad;
  const height = rows * IMG_SIZE + (rows + 1) * pad;

  els.canvas.width = width;
  els.canvas.height = height;
  ctx.fillStyle = "#11131a";
  ctx.fillRect(0, 0, width, height);

  const imgData = ctx.createImageData(IMG_SIZE, IMG_SIZE);
  for (let idx = 0; idx < numCats; idx++) {
    writeSingleImage(allPixels, idx, imgData.data);
    const r = Math.floor(idx / cols);
    const c = idx % cols;
    const x = pad + c * (IMG_SIZE + pad);
    const y = pad + r * (IMG_SIZE + pad);
    ctx.putImageData(imgData, x, y);
  }
}

function writeSingleImage(chwFloatArray, batchIndex, rgbaUint8) {
  const planeSize = IMG_SIZE * IMG_SIZE;
  const base = batchIndex * 3 * planeSize;
  const rOff = base;
  const gOff = base + planeSize;
  const bOff = base + 2 * planeSize;

  for (let p = 0; p < planeSize; p++) {
    const r = Math.max(-1, Math.min(1, chwFloatArray[rOff + p])) * 127.5 + 127.5;
    const g = Math.max(-1, Math.min(1, chwFloatArray[gOff + p])) * 127.5 + 127.5;
    const b = Math.max(-1, Math.min(1, chwFloatArray[bOff + p])) * 127.5 + 127.5;
    const o = p * 4;
    rgbaUint8[o] = r;
    rgbaUint8[o + 1] = g;
    rgbaUint8[o + 2] = b;
    rgbaUint8[o + 3] = 255;
  }
}

async function generate({ forceFixedSeed = false } = {}) {
  if (!session || isGenerating) return;
  isGenerating = true;
  els.generateBtn.disabled = true;
  els.generateBtn.textContent = "Generating…";

  try {
    const numCats = Number(els.layout.value);
    const cols = Math.round(Math.sqrt(numCats));
    let usedSeed = Number(els.seed.value) || 0;
    if (!forceFixedSeed && els.randomize.checked) {
      usedSeed = Math.floor(Math.random() * 2147483647);
      els.seed.value = String(usedSeed);
    }

    const psiPoseVal = Number(els.psiPose.value);
    const psiColorVal = Number(els.psiColor.value);
    const cutoffVal = Number(els.cutoff.value);

    const rng = mulberry32(usedSeed);
    const zPoseAll = randnFloat32(numCats * Z_DIM, rng);
    const zColorAll = randnFloat32(numCats * Z_DIM, rng);

    const psiPoseTensor = new ort.Tensor("float32", new Float32Array([psiPoseVal]), [1]);
    const psiColorTensor = new ort.Tensor("float32", new Float32Array([psiColorVal]), [1]);
    const cutoffTensor = new ort.Tensor("int64", BigInt64Array.from([BigInt(cutoffVal)]), [1]);

    const t0 = performance.now();
    const chunkSize = activeBackend === "WebGPU" ? 9 : 4;
    const pixelsPerImg = 3 * IMG_SIZE * IMG_SIZE;
    const allPixels = new Float32Array(numCats * pixelsPerImg);

    for (let start = 0; start < numCats; start += chunkSize) {
      const count = Math.min(chunkSize, numCats - start);
      const zpChunk = zPoseAll.subarray(start * Z_DIM, (start + count) * Z_DIM);
      const zcChunk = zColorAll.subarray(start * Z_DIM, (start + count) * Z_DIM);

      const results = await session.run({
        z_pose: new ort.Tensor("float32", zpChunk, [count, Z_DIM]),
        z_color: new ort.Tensor("float32", zcChunk, [count, Z_DIM]),
        psi_pose: psiPoseTensor,
        psi_color: psiColorTensor,
        cutoff: cutoffTensor,
      });

      allPixels.set(results.rgb.data, start * pixelsPerImg);
      els.status.textContent = `Synthesizing ${Math.min(start + count, numCats)}/${numCats} cats…`;
      await new Promise((r) => setTimeout(r, 0));
    }

    renderBatchToCanvas(allPixels, numCats, cols);
    const elapsedMs = Math.round(performance.now() - t0);

    els.status.innerHTML =
      `Generated <strong>${numCats}</strong> cat${numCats > 1 ? "s" : ""} in <strong>${elapsedMs} ms</strong> ` +
      `via <code>${activeBackend}</code> • Seed <code>${usedSeed}</code> • ` +
      `<code>psi_pose=${psiPoseVal.toFixed(2)}</code>, <code>psi_color=${psiColorVal.toFixed(2)}</code>, <code>cutoff=${cutoffVal}</code>`;
  } catch (err) {
    console.error(err);
    els.status.textContent = `Generation error: ${err.message}`;
  } finally {
    isGenerating = false;
    els.generateBtn.disabled = false;
    els.generateBtn.textContent = "✨ Generate Cats";
  }
}

function syncSliderLabels() {
  els.psiPoseVal.textContent = Number(els.psiPose.value).toFixed(2);
  els.psiColorVal.textContent = Number(els.psiColor.value).toFixed(2);
  els.cutoffVal.textContent = String(els.cutoff.value);
}

els.psiPose.addEventListener("input", syncSliderLabels);
els.psiColor.addEventListener("input", syncSliderLabels);
els.cutoff.addEventListener("input", syncSliderLabels);

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const p = PRESETS[btn.dataset.preset];
    if (!p) return;
    els.psiPose.value = String(p.psiPose);
    els.psiColor.value = String(p.psiColor);
    els.cutoff.value = String(p.cutoff);
    syncSliderLabels();
  });
});

els.generateBtn.addEventListener("click", () => generate());

els.downloadBtn.addEventListener("click", () => {
  const link = document.createElement("a");
  link.download = `catgan_v4_seed${els.seed.value}.png`;
  link.href = els.canvas.toDataURL("image/png");
  link.click();
});

syncSliderLabels();
initModel();
