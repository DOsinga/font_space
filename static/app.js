const fontSpace = document.getElementById("font-space");
const control = selector => fontSpace.querySelector(selector);
const sample = control("#sample"), editor = control("#text"), save = control("#save"), guides = control("#guides");
const letters = control("#letters"), message = control("#status");
const palette = [...fontSpace.querySelectorAll(".palette button")];
const assetBase = document.currentScript.src || document.baseURI;
const models = [
  {input: control("#fitted-model"), catalog: studio, weights: model.weights, inline: "weights", channels: [6, 2, 6]},
  {input: control("#transformer-model"), catalog: transformer, weights: model.transformerWeights,
    inline: "transformer-weights", channels: [68, 33, 12]}
];
let active, swatch = palette[0], text = editor.value;
let face, selected, idle = false, timer;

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

function alphabet() {
  if (face.glyphs.size !== model.chars.length) return;
  models[selected].last = face;
  [...letters.children].forEach((canvas, i) => paint(canvas, model.chars[i], face.glyphs, "#171815", "letter"));
  diagram(face.maps);
  letters.setAttribute("aria-busy", "false");
}

function diagram(maps) {
  const bars = control("#font-values").getContext("2d");
  bars.clearRect(0, 0, 160, 60);
  bars.fillStyle = "#2c46e8";
  const scale = 30 / Math.max(.001, ...face.style.map(Math.abs));
  face.style.forEach((v, i) => bars.fillRect(i * 4, 30, 3, -v * scale));

  const q = face.glyphs.get("Q");
  const ink = q.field.map(v => 1 / (1 + Math.exp(-v)));
  fontSpace.querySelectorAll(".grid-map").forEach((canvas, i) => {
    const values = maps[i] ?? ink;
    const peak = maps[i] ? Math.max(.001, ...values) : 1;
    const ctx = canvas.getContext("2d");
    const size = canvas.width;
    ctx.clearRect(0, 0, size, size);
    ctx.fillStyle = maps[i] ? "#2c46e8" : "#171815";
    values.forEach((v, j) => {
      ctx.globalAlpha = Math.max(0, v) / peak;
      ctx.fillRect(j % size, Math.floor(j / size), 1, 1);
    });
  });
  paint(control("#drawn-q"), "Q", face.glyphs, "#fffefa", "letter");
}

// Each worker has at most one request in flight. Slider moves take priority over the alphabet.
function draw() {
  const decoder = models[selected];
  if (!decoder.worker || decoder.drawing) return;
  const target = face;
  let chars = previewChars().filter(c => !target.glyphs.has(c));
  if (!chars.length && idle) chars = [...model.chars].filter(c => !target.glyphs.has(c)).slice(0, 6);
  if (!chars.length) return;
  decoder.drawing = true;
  decoder.worker.onmessage = ({data}) => {
    decoder.drawing = false;
    if (data.error) return failed(decoder, data.error);
    if (decoder !== models[selected]) return;
    chars.forEach((c, i) => target.glyphs.set(c, glyph(data.result.subarray(i*4096, (i+1)*4096))));
    if (data.maps) target.maps = data.maps;
    if (save.disabled) preview(target);
    if (target === face && target.glyphs.size === model.chars.length) alphabet();
    draw();
  };
  decoder.worker.postMessage({style: target.style, letters: chars.map(c => model.chars.indexOf(c)),
    inspect: chars.indexOf("Q"), channels: decoder.channels});
}

const catalog = Object.keys(studio.fonts).sort((a, b) => a.localeCompare(b));
const features = ["bold", "italic", "serifs"];
const fraction = control("#fraction");
const currentEdit = "Current edit";
let base, settings, offsets, custom, endpoints;
let editing = true;

function named(name) {
  return {
    name, vectors: models.map(m => m.catalog.fonts[name]), family: name.replace(/( Bold)?( Italic)?$/, ""),
    bold: name.includes(" Bold"), italic: name.endsWith(" Italic"), serifs: studio.serifs.includes(name)
  };
}

const base62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
const midpoint = 62 * 62 / 2;

function fontHash(vector) {
  return vector.map(value => {
    // Feature changes can push a slider beyond ±1.25. Use coarser steps out there.
    const x = Number(Math.abs(value).toFixed(3));
    const steps = x <= 1.25 ? x * 1000 : 1250 + (x - 1.25) * 200;
    const code = midpoint + Math.sign(value) * Math.round(steps);
    const n = Math.max(0, Math.min(62 * 62 - 1, code));
    return base62[Math.floor(n / 62)] + base62[n % 62];
  }).join("");
}

function loadFont() {
  const shared = location.hash.match(/^#(t-)?([0-9A-Za-z]{80})$/);
  selectModel(shared?.[1] ? 1 : 0);
  custom = null;
  endpoints = [null, named("Arial Black")];
  fraction.value = fraction.defaultValue;
  if (!shared) return selectFont(named("Times New Roman"));
  const hash = shared[2];

  const vector = hash.match(/../g).map(([a, b]) => {
    const steps = base62.indexOf(a) * 62 + base62.indexOf(b) - midpoint;
    const x = Math.abs(steps);
    return Math.sign(steps) * (x <= 1250 ? x / 1000 : 1.25 + (x - 1250) / 200);
  });

  // A shared vector has no coordinates in the other model. Use the closest named face there.
  let closest, distance = Infinity;
  for (const name of catalog) {
    const d = models[selected].catalog.fonts[name].reduce((sum, v, i) => sum + (v - vector[i]) ** 2, 0);
    if (d < distance) {
      closest = name;
      distance = d;
    }
  }
  const font = named(closest);
  if (fontHash(font.vectors[selected]) === hash) return selectFont(font);
  font.vectors[selected] = vector;
  custom = {...font, name: "Shared font", family: null, sharedModel: selected, closest};
  selectFont(custom);
}

function styledVector(index) {
  const data = models[index].catalog;
  const {bold, italic, serifs} = settings;
  const family = base.family;
  const variant = family + (bold ? " Bold" : "") + (italic ? " Italic" : "");
  let vector = family && data.fonts[variant];
  if (!vector) {
    const regular = data.fonts[family];
    const heavy = data.fonts[family + " Bold"], slanted = data.fonts[family + " Italic"];
    vector = base.vectors[index].map((v, i) => {
      const weight = regular && heavy ? heavy[i] - regular[i] : data.bold[i];
      const tilt = regular && slanted ? slanted[i] - regular[i] : data.italic[i];
      return v + (bold - base.bold) * weight + (italic - base.italic) * tilt;
    });
  }
  return vector.map((v, i) => v + (base.serifs - serifs) * data.sans[i]);
}

function hasChanges() {
  return features.some(key => settings[key] !== base[key]) || offsets[selected].some(x => Math.abs(x) > .00001);
}

function currentFont() {
  const vectors = models.map((_, j) => styledVector(j).map((v, i) => v + offsets[j][i]));
  return {...settings, vectors, name: base.name + (hasChanges() ? " · edited" : "")};
}

function blend() {
  const a = endpoints[0] ?? currentFont(), b = endpoints[1] ?? currentFont();
  const t = fraction.valueAsNumber / 100;
  const vectors = a.vectors.map((av, j) => av.map((v, i) => (1 - t) * v + t * b.vectors[j][i]));
  return {...(t < .5 ? a : b), name: "Custom blend", family: null, vectors};
}

function searchBox(node, options, selected, pick) {
  node.append(control("#picker").content.cloneNode(true));
  const input = node.querySelector("input"), list = node.querySelector(".face-menu");
  list.id = node.id + "-list";
  input.setAttribute("aria-controls", list.id);
  input.setAttribute("aria-label", node.dataset.label);
  list.setAttribute("aria-label", node.dataset.label);
  let rows = [], index = -1;

  function highlight(i, scroll) {
    list.children[index]?.setAttribute("aria-selected", "false");
    index = i;
    const option = list.children[i];
    if (!option) {
      input.removeAttribute("aria-activedescendant");
      return;
    }
    option.setAttribute("aria-selected", "true");
    input.setAttribute("aria-activedescendant", option.id);
    if (scroll) list.scrollTop = option.offsetTop - (list.clientHeight - option.offsetHeight) / 2;
  }

  function show(query) {
    const term = query.toLowerCase().trim();
    const rank = name => name.toLowerCase().indexOf(term);
    rows = options().filter(name => rank(name) !== -1);
    if (term) rows.sort((a, b) => rank(a) - rank(b));
    list.replaceChildren();
    index = -1;
    rows.forEach((name, i) => {
      const row = document.createElement("div");
      row.id = list.id + "-" + i;
      row.setAttribute("role", "option");
      row.textContent = name;
      row.onmousemove = () => highlight(i, false);
      row.onmousedown = e => e.preventDefault();
      row.onclick = () => { pick(name); input.blur(); };
      list.append(row);
    });
    if (!rows.length) {
      const empty = document.createElement("div");
      empty.className = "no-results";
      empty.textContent = "No matching fonts";
      list.append(empty);
    }
    input.setAttribute("aria-expanded", "true");
    list.hidden = false;
    const start = term ? 0 : Math.max(0, rows.indexOf(selected()));
    highlight(rows.length ? start : -1, true);
  }

  function close() {
    input.value = selected();
    list.hidden = true;
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
  }

  input.onfocus = input.onclick = () => {
    if (list.hidden) {
      input.select();
      show("");
    }
  };
  input.oninput = () => show(input.value);
  input.onblur = close;
  input.onkeydown = e => {
    if (e.key === "Escape") {
      close();
      input.select();
    } else if (e.key === "Enter" && !list.hidden) {
      if (index >= 0) {
        pick(rows[index]);
        close();
        input.select();
      }
    } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      if (list.hidden) show("");
      else if (rows.length) highlight((index + (e.key === "ArrowDown" ? 1 : -1) + rows.length) % rows.length, true);
    } else return;
    e.preventDefault();
  };
  return close;
}

const editName = searchBox(control("#start-face"), () => custom ? [custom.name, ...catalog] : catalog,
  () => base.name, name => selectFont(name === custom?.name ? custom : named(name)));
const mixInputs = ["#first", "#second"].map((id, i) => searchBox(control(id),
  () => [currentEdit, ...catalog],
  () => (endpoints[i] ?? currentFont()).name,
  name => {
    endpoints[i] = name === currentEdit ? null : named(name);
    renderStyle();
  }));

const dimensions = Array.from({length: 40}, (_, i) => {
  const input = document.createElement("input");
  input.type = "range";
  input.step = ".001";
  input.setAttribute("aria-label", "Dimension " + (i + 1));
  input.oninput = () => {
    offsets[selected][i] = input.valueAsNumber - styledVector(selected)[i];
    renderStyle();
  };
  control("#dimensions").append(input);
  return input;
});

function selectFont(font) {
  base = font;
  offsets = models.map(() => Array(40).fill(0));
  resetSettings();
  editName();
  changeMode(true);
}

function resetSettings() {
  settings = {bold: base.bold, italic: base.italic, serifs: base.serifs};
}

function renderStyle() {
  const anchor = (editing ? base : endpoints[0] ?? currentFont()).vectors[selected];
  const {name, vectors} = editing ? currentFont() : blend();
  const vector = vectors[selected];
  if (editing) {
    for (const key of features) control("#" + key).setAttribute("aria-pressed", settings[key]);
    control("#reset").disabled = !hasChanges();
  } else {
    const percent = fraction.valueAsNumber;
    control("#part-a").value = (100 - percent) + "%";
    control("#part-b").value = percent + "%";
    fraction.style.setProperty("--high", percent + "%");
  }
  dimensions.forEach((input, i) => {
    const v = vector[i], original = anchor[i];
    const radius = Math.max(1.25, Math.ceil(Math.max(Math.abs(v), Math.abs(original)) * 4) / 4);
    input.min = -radius;
    input.max = radius;
    input.disabled = !editing;
    input.value = v.toFixed(3);
    const pos = 50 + v * 50 / radius;
    input.style.setProperty("--low", Math.min(50, pos) + "%");
    input.style.setProperty("--high", Math.max(50, pos) + "%");
    input.style.setProperty("--origin", (50 + original * 50 / radius) + "%");
  });
  active = name;
  clearTimeout(timer);
  const hash = (selected ? "#t-" : "#") + fontHash(vector);
  const last = models[selected].last;
  if (last && vector.every((v, i) => v === last.style[i])) {
    face = last;
    preview();
    alphabet();
    if (location.hash !== hash) history.replaceState(history.state, "", hash);
    return;
  }
  face = {style: vector, glyphs: new Map()};
  save.disabled = true;
  letters.setAttribute("aria-busy", "true");
  idle = false;
  timer = setTimeout(() => {
    idle = true;
    draw();
    if (location.hash !== hash) history.replaceState(history.state, "", hash);
  }, 120);
  draw();
}

function changeMode(edit) {
  editing = edit;
  for (const mode of ["edit", "blend"]) {
    const tab = control("#" + mode);
    const current = (mode === "edit") === edit;
    tab.setAttribute("aria-selected", current);
    tab.tabIndex = current ? 0 : -1;
    control("#" + tab.getAttribute("aria-controls")).hidden = !current;
  }
  let description = edit ? "Gray marks show the starting values." : "The sliders follow the blend.";
  if (edit && base.closest && base.sharedModel !== selected) description = "Using the closest named font, " + base.closest + ".";
  control("#descriptor").textContent = description;
  if (!edit) mixInputs.forEach(sync => sync());
  renderStyle();
}

control("#edit").onclick = () => changeMode(true);
control("#blend").onclick = () => changeMode(false);
control(".modes").onkeydown = event => {
  if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
  event.preventDefault();
  changeMode(event.key === "Home" || (event.key !== "End" && !editing));
  control(editing ? "#edit" : "#blend").focus();
};
for (const key of features) control("#" + key).onclick = () => {
  settings[key] = !settings[key];
  renderStyle();
};
fraction.oninput = renderStyle;
control("#use-blend").onclick = () => {
  custom = blend();
  // Freeze any live endpoint before replacing the edit it refers to.
  endpoints[0] ??= currentFont();
  endpoints[1] ??= currentFont();
  selectFont(custom);
  control("#edit").focus();
};
control("#reset").onclick = () => {
  resetSettings();
  offsets[selected].fill(0);
  renderStyle();
};

models.forEach(({input}, i) => input.onchange = () => {
  selectModel(i);
  changeMode(editing);
});

for (const c of model.chars) {
  const canvas = document.createElement("canvas");
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", c);
  letters.append(canvas);
}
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

function failed(decoder, error) {
  decoder.worker?.terminate();
  decoder.worker = null;
  decoder.loading = false;
  decoder.drawing = false;
  console.error(error);
  if (decoder !== models[selected]) return;
  message.hidden = false;
  message.textContent = "Couldn’t load this model. Switch models or reload the page to retry.";
}

function selectModel(index) {
  selected = index;
  const decoder = models[index];
  decoder.input.checked = true;
  if (decoder.worker) return;
  sample.getContext("2d").clearRect(0, 0, sample.width, sample.height);
  message.hidden = false;
  message.textContent = "Loading the font model…";
  if (!decoder.loading) {
    decoder.loading = true;
    start(decoder).catch(error => failed(decoder, error));
  }
}

async function start(decoder) {
  const embedded = document.getElementById(decoder.inline);
  let weights;
  if (embedded) {
    weights = decode(embedded.textContent);
  } else {
    const response = await fetch(new URL(decoder.weights, assetBase));
    if (!response.ok) throw Error("Model download failed");
    weights = await response.arrayBuffer();
  }
  const script = document.getElementById("worker");
  let worker;
  if (script) {
    const js = URL.createObjectURL(new Blob([script.textContent], {type: "text/javascript"}));
    worker = new Worker(js);
    URL.revokeObjectURL(js);
  } else {
    worker = new Worker(new URL("worker.js?v=3", assetBase));
  }
  worker.onerror = error => failed(decoder, error);
  worker.onmessage = ({data}) => {
    if (data.error) return failed(decoder, data.error);
    decoder.worker = worker;
    decoder.loading = false;
    if (decoder === models[selected]) draw();
  };
  worker.postMessage({wasm: decode(wasm), weights, layers: model.layers}, [weights]);
}

window.addEventListener("hashchange", loadFont);
loadFont();
new ResizeObserver(() => {
  preview();
  alphabet();
}).observe(sample);
