"""Package the paired decoder as a static site and an offline HTML file."""
import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from compare_original import CACHE, load
from embed import load_font_data
from export_explorer import learn_axes
from paired import GlyphDecoder
from prepare import CHARS

WEB = Path(__file__).with_name("web")
FACES = {"Serif": 28652, "Sans": 4977, "Italic": 52080, "Bold": 56120,
         "Narrow": 22999, "Square": 51337, "Wide": 37761, "Oblique": 24323}


def pack(checkpoint, axes):
    styles = checkpoint["styles"]
    if styles.shape != (56443, 40) or checkpoint["variant"] != "pairs":
        raise ValueError("Expected the 40-dimensional paired model")
    layers = []
    data = bytearray()
    for layer in GlyphDecoder(checkpoint).base:
        if not isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d)):
            continue
        w = layer.weight.detach()
        if w.ndim == 4:
            w = w.permute(0, 2, 3, 1)
        w = w.flatten(1)
        scale = w.abs().amax(1).clamp_min(1e-8) / 127
        data.extend(scale.numpy().astype("<f4").tobytes())
        if layer.bias is not None:
            data.extend(layer.bias.detach().numpy().astype("<f4").tobytes())
        data.extend((w / scale[:, None]).round().to(torch.int8).numpy().tobytes())
        layers.append([*w.shape, layer.bias is not None])
    faces = {name: styles[i].tolist() for name, i in FACES.items()}
    return dict(chars=CHARS, layers=layers, faces=faces, axes=axes.tolist()), data


def write_site(out, wasm, metadata, data):
    out.mkdir(parents=True, exist_ok=True)
    name = f"font-space-{sha256(data).hexdigest()[:12]}.bin"
    (out / name).write_bytes(data)
    html = (WEB / "index.html").read_text()
    for file in ("style.css", "worker.js", "app.js"):
        html = html.replace("{{" + file + "}}", (WEB / file).read_text())
    html = html.replace("{{metadata}}", json.dumps(metadata, separators=(",", ":")))
    html = html.replace("{{wasm}}", b64encode(wasm).decode("ascii"))
    (out / "index.html").write_text(html.replace("{{binary}}", name))
    with ZipFile(out / "font-space-site.zip", "w", ZIP_DEFLATED) as archive:
        for file in ("index.html", name):
            archive.write(out / file, file)
    payload = b64encode(data).decode("ascii")
    (out / "font-space.html").write_text(html.replace("{{binary}}", payload))
    print(f"{out} · {len(data):,} bytes of weights · {len(wasm):,} bytes of WebAssembly")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/paired-film/pairs/model.pt"))
    parser.add_argument("--data", type=Path, default=CACHE / "bernhardsson-fonts.hdf5")
    parser.add_argument("--wasm", type=Path, default=Path("runs/decoder.wasm"))
    parser.add_argument("--out", type=Path, default=Path("runs/browser"))
    args = parser.parse_args()
    torch.set_num_threads(6)
    checkpoint = load(args.checkpoint)
    _, axes = learn_axes(checkpoint["styles"], load_font_data(args.data)["glyphs"])
    write_site(args.out, args.wasm.read_bytes(), *pack(checkpoint, axes))


if __name__ == "__main__":
    main()
