let net, style;

async function initialize({wasm, weights, layers}) {
  const {instance} = await WebAssembly.instantiate(wasm);
  net = instance.exports;
  style = new Float32Array(net.memory.buffer, net.style(), 40);
  const target = new Float32Array(net.memory.buffer, net.weights());
  let offset = 0, index = 0;
  for (const [rows, cols, hasBias] of layers) {
    const scales = new Float32Array(weights, offset, rows);
    offset += rows * 4;
    const bias = new Float32Array(weights, offset, hasBias ? rows : 0);
    offset += bias.byteLength;
    const values = new Int8Array(weights, offset, rows * cols);
    offset += values.length;
    let k = 0;
    for (const scale of scales) {
      for (let i = 0; i < cols; i++) target[index++] = scale * values[k++];
    }
    target.set(bias, index);
    index += bias.length;
  }
  if (offset !== weights.byteLength || index !== 7452672) throw Error("Unexpected model size");
}

function featureMap(size, channels, channel) {
  const grid = new Float32Array(net.memory.buffer, net.features(size), (size + 2) ** 2 * channels);
  const map = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const cell = (y + 1) * (size + 2) + x + 1;
      map[y * size + x] = grid[cell * channels + channel];
    }
  }
  return map;
}

self.onmessage = async ({data}) => {
  try {
    if (data.wasm) {
      await initialize(data);
      self.postMessage("ready");
      return;
    }
    style.set(data.style);
    const result = new Float32Array(data.letters.length * 4096);
    let maps;
    data.letters.forEach((letter, i) => {
      const ptr = net.predict(letter);
      result.set(new Float32Array(net.memory.buffer, ptr, 4096), i * 4096);
      if (i === data.inspect) {
        // These channels respond to strokes in Q. The next prediction reuses the grids.
        const [a, b, c] = data.channels;
        maps = [featureMap(8, 96, a), featureMap(16, 48, b), featureMap(32, 16, c)];
      }
    });
    self.postMessage({result, maps}, [result.buffer]);
  } catch (error) {
    self.postMessage({error: error.message});
  }
};
