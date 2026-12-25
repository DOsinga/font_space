const fontSpace = document.getElementById("font-space");
const control = selector => fontSpace.querySelector(selector);
const sample = control("#sample"), editor = control("#text"), save = control("#save"), guides = control("#guides");
const presets = control("#presets"), letters = control("#letters"), message = control("#status");
const ranges = [...fontSpace.querySelectorAll("input[type=range]")];
const names = Object.keys(model.faces);
const palette = [...fontSpace.querySelectorAll(".palette button")];
const thumbnails = new Map();
let active = names[0], swatch = palette[0], text = editor.value;
let face, worker, ready = false, drawing = false, idle = false, timer;

function glyph(field) {
  let left = 64, right = 0, top = 64, bottom = 0;
  for (let i = 0; i < field.length; i++) {
    if (field[i] <= 0) continue;
    const x = i % 64, y = i >> 6;
    left = Math.min(left, x);
    right = Math.max(right, x + 1);
    top = Math.min(top, y);
    bottom = Math.max(bottom, y + 1);
  }
  if (!right) return {field, left: 16, right: 48, top: 0, bottom: 64};
  return {field, left, right, top, bottom};
}

// The slope of the interpolated field converts logits to distance in output pixels.
function ink(image, g, scale, x0, y0) {
  const {data, width, height} = image;
  const start = Math.max(0, Math.round(x0 + Math.max(0, g.left - 1) * scale));
  const end = Math.min(width, Math.round(x0 + Math.min(64, g.right + 1) * scale));
  const first = Math.max(0, Math.round(y0 + Math.max(0, g.top - 1) * scale));
  const last = Math.min(height, Math.round(y0 + Math.min(64, g.bottom + 1) * scale));
  const z = g.field;
  for (let y = first; y < last; y++) {
    const sy = Math.max(0, Math.min(63, (y + .5 - y0) / scale - .5));
    const iy = Math.min(62, Math.floor(sy)), v = sy - iy;
    for (let x = start; x < end; x++) {
      const sx = Math.max(0, Math.min(63, (x + .5 - x0) / scale - .5));
      const ix = Math.min(62, Math.floor(sx)), u = sx - ix;
      const i = iy * 64 + ix;
      const a = z[i], b = z[i+1], c = z[i+64], d = z[i+65];
      const upper = a + u * (b-a), lower = c + u * (d-c);
      const dx = (b-a) * (1-v) + (d-c) * v, dy = lower - upper;
      const distance = (upper + v * dy) * scale / Math.sqrt(dx*dx + dy*dy + 1e-12);
      data[4 * (y * width + x) + 3] = 255 * (.5 + distance);
    }
  }
}

function fit(canvas) {
  const ratio = Math.min(2.5, window.devicePixelRatio || 1);
  const w = Math.round(canvas.clientWidth * ratio), h = Math.round(canvas.clientHeight * ratio);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
}

function paint(canvas, word, glyphs, color, mode) {
  if (mode !== "png") fit(canvas);
  const {width: w, height: h} = canvas;
  if (!w || !h) return;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  if (!word) return;
  const row = Array.from(word, c => glyphs.get(c));
  const gap = 3.5;
  let length = -gap, top = 64, bottom = 0;
  for (const g of row) {
    if (!g) {
      length += 17;
      continue;
    }
    length += g.right - g.left + gap;
    top = Math.min(top, g.top);
    bottom = Math.max(bottom, g.bottom);
  }
  const preview = mode === "sample";
  const height = bottom - top;
  let scale = Math.min(w * .92 / length, h * .91 / height);
  if (preview) scale = Math.min(w * .86 / length, h * .72 / height, h / 46);
  if (mode === "letter") scale = Math.min(w, h) / 72;
  const y = mode === "letter" ? (h - 64 * scale) / 2 : h * (preview ? .465 : .5) - (top + bottom) * scale / 2;
  let x = (w - length * scale) / 2;
  const image = ctx.createImageData(w, h);
  for (const g of row) {
    if (g) {
      ink(image, g, scale, x - g.left * scale, y);
      x += (g.right - g.left + gap) * scale;
    } else x += 17 * scale;
  }
  ctx.putImageData(image, 0, 0);
  ctx.save();
  ctx.globalCompositeOperation = "source-in";
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, w, h);
  if (preview && guides.getAttribute("aria-pressed") === "true") {
    const dpr = w / canvas.clientWidth;
    const cap = glyphs.get("H"), small = glyphs.get("x");
    ctx.globalCompositeOperation = "destination-over";
    ctx.strokeStyle = color;
    ctx.lineWidth = dpr;
    for (const level of [cap.top, small.top, cap.bottom]) {
      const p = Math.round(y + level * scale);
      if (p < 6*dpr || p > h-6*dpr) continue;
      ctx.globalAlpha = .3;
      ctx.setLineDash([4*dpr, 5*dpr]);
      ctx.beginPath();
      ctx.moveTo(0, p);
      ctx.lineTo(w, p);
      ctx.stroke();
      ctx.globalAlpha = .75;
      ctx.fillRect(0, p, 10*dpr, dpr);
      ctx.fillRect(w - 10*dpr, p, 10*dpr, dpr);
    }
  }
  ctx.restore();
}

function previewChars() {
  return [...new Set(text.replaceAll(" ", "") + "Hx")];
}

function preview(target = face) {
  if (!previewChars().every(c => target.glyphs.has(c))) return;
  paint(sample, text, target.glyphs, swatch.style.getPropertyValue("--ink"), "sample");
  if (target !== face) return;
  sample.setAttribute("aria-label", text ? text + " in the generated " + active + " style" : "Enter preview text");
  message.hidden = !!text;
  if (!text) message.textContent = "Type a word above";
  save.disabled = !text;
}

function thumbnail(button) {
  const pair = thumbnails.get(button);
  if (pair) paint(button.firstChild, "Aa", pair, active === button.value ? "#2c46e8" : "#1b1b19", "pair");
}

function alphabet() {
  if (face.glyphs.size !== model.chars.length) return;
  [...letters.children].forEach((canvas, i) => paint(canvas, model.chars[i], face.glyphs, "#171815", "letter"));
  letters.setAttribute("aria-busy", "false");
}

// Only one request can be in flight. A slider move supersedes any queued alphabet work.
function draw() {
  if (!ready || drawing) return;
  const target = face;
  let chars = previewChars().filter(c => !target.glyphs.has(c));
  let button;
  if (!chars.length) {
    button = [...presets.children].find(b => !thumbnails.has(b));
    if (button) chars = ["A", "a"];
    else if (idle) chars = [...model.chars].filter(c => !target.glyphs.has(c)).slice(0, 6);
  }
  if (!chars.length) return;
  drawing = true;
  const style = button ? model.faces[button.value] : target.style;
  worker.onmessage = ({data}) => {
    if (data.error) return failed(data.error);
    drawing = false;
    const out = button ? new Map() : target.glyphs;
    chars.forEach((c, i) => out.set(c, glyph(data.subarray(i*4096, (i+1)*4096))));
    if (button) {
      thumbnails.set(button, out);
      thumbnail(button);
    } else {
      if (save.disabled) preview(target);
      if (target === face && out.size === model.chars.length) alphabet();
    }
    draw();
  };
  worker.postMessage({style, letters: chars.map(c => model.chars.indexOf(c))});
}

function adjust() {
  const [a, b, c] = ranges.map(input => {
    const v = input.valueAsNumber;
    input.previousElementSibling.value = (v > 0 ? "+" : "") + v;
    input.style.setProperty("--low", Math.min(50, 50 + v/2) + "%");
    input.style.setProperty("--high", Math.max(50, 50 + v/2) + "%");
    return v / 100;
  });
  const weight = a * (a < 0 ? .8 : 1.2), width = b * (b < 0 ? 1.05 : .7);
  const [dw, dx, ds] = model.axes;
  const style = model.faces[active].map((x, i) => x + weight * dw[i] + width * dx[i] + c * 1.4 * ds[i]);
  face = {style, glyphs: new Map()};
  save.disabled = true;
  letters.setAttribute("aria-busy", "true");
  idle = false;
  clearTimeout(timer);
  timer = setTimeout(() => { idle = true; draw(); }, 120);
  draw();
}

function choose(name) {
  active = name;
  for (const button of presets.children) {
    button.setAttribute("aria-pressed", String(button.value === active));
    thumbnail(button);
  }
  adjust();
}

for (const name of names) {
  const button = document.createElement("button");
  button.value = name;
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-hidden", "true");
  button.append(canvas, name);
  button.onclick = () => choose(name);
  presets.append(button);
}
for (const c of model.chars) {
  const canvas = document.createElement("canvas");
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", c);
  letters.append(canvas);
}
for (const input of ranges) input.oninput = adjust;
control("#reset").onclick = () => {
  for (const input of ranges) input.value = 0;
  adjust();
};
control("#shuffle").onclick = () => {
  const other = names.filter(name => name !== active);
  for (const input of ranges) input.value = Math.round(130 * Math.random() - 65);
  choose(other[Math.floor(Math.random() * other.length)]);
};
editor.oninput = () => {
  const pos = editor.selectionStart;
  const allowed = s => s.replace(/[^A-Za-z0-9 ]/g, "");
  const clean = allowed(editor.value);
  const changed = clean !== editor.value;
  control("#hint").textContent = changed ? "Use A–Z, a–z, digits and spaces" : "";
  if (changed) {
    const next = allowed(editor.value.slice(0, pos)).length;
    editor.value = clean;
    editor.setSelectionRange(next, next);
  }
  text = clean.trim();
  save.disabled = true;
  preview();
  draw();
};
sample.onclick = () => { editor.focus(); editor.select(); };
guides.onclick = () => {
  guides.setAttribute("aria-pressed", String(guides.getAttribute("aria-pressed") !== "true"));
  preview();
};
for (const button of palette) button.onclick = () => {
  swatch.setAttribute("aria-pressed", "false");
  swatch = button;
  swatch.setAttribute("aria-pressed", "true");
  for (const prop of ["--ink", "--background"]) {
    control(".specimen").style.setProperty(prop, swatch.style.getPropertyValue(prop));
  }
  preview();
};
save.hidden = new URLSearchParams(location.search).get("debug") !== "1";
save.onclick = () => {
  const canvas = document.createElement("canvas");
  canvas.width = 2400;
  canvas.height = 1000;
  paint(canvas, text, face.glyphs, swatch.style.getPropertyValue("--ink"), "png");
  const ctx = canvas.getContext("2d");
  ctx.globalCompositeOperation = "destination-over";
  ctx.fillStyle = swatch.style.getPropertyValue("--background");
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const filename = "font-space-" + text.replaceAll(" ", "-") + ".png";
  canvas.toBlob(blob => {
    const link = document.createElement("a");
    link.download = filename;
    link.href = URL.createObjectURL(blob);
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  });
};

function decode(encoded) {
  const s = atob(encoded), bytes = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
  return bytes.buffer;
}

function failed(error) {
  ready = false;
  message.hidden = false;
  message.textContent = "Couldn’t load the model. Try the offline file or a recent browser with WebAssembly SIMD.";
  console.error(error);
}

async function start() {
  const base = document.currentScript.src || document.baseURI;
  const embedded = document.getElementById("weights");
  let weights;
  if (embedded) {
    weights = decode(embedded.textContent);
  } else {
    const response = await fetch(new URL(model.weights, base));
    if (!response.ok) throw Error("Model download failed");
    weights = await response.arrayBuffer();
  }
  const script = document.getElementById("worker");
  if (script) {
    const js = URL.createObjectURL(new Blob([script.textContent], {type: "text/javascript"}));
    worker = new Worker(js);
    URL.revokeObjectURL(js);
  } else {
    worker = new Worker(new URL("worker.js", base));
  }
  worker.onerror = failed;
  worker.onmessage = ({data}) => {
    if (data.error) return failed(data.error);
    ready = true;
    draw();
  };
  worker.postMessage({wasm: decode(wasm), weights, layers: model.layers}, [weights]);
}

choose(active);
new ResizeObserver(() => {
  preview();
  for (const button of presets.children) thumbnail(button);
  alphabet();
}).observe(sample);
start().catch(failed);
