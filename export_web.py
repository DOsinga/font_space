"""Package the paired decoder for Django, a static host and offline use."""
import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path

import torch

from build_web import STATIC, write_site
from compare_original import load
from paired import GlyphDecoder
from prepare import CHARS


def pack(checkpoint):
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
    return dict(chars=CHARS, layers=layers), data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/paired-film/pairs/model.pt"))
    parser.add_argument("--wasm", type=Path, default=Path("runs/decoder.wasm"))
    parser.add_argument("--out", type=Path, default=Path("runs/browser"))
    parser.add_argument("--project", action="store_true", help="Update the model files served by Django")
    args = parser.parse_args()
    torch.set_num_threads(6)
    checkpoint = load(args.checkpoint)
    metadata, data = pack(checkpoint)
    wasm = args.wasm.read_bytes()
    name = f"font-space-{sha256(data).hexdigest()[:12]}.bin"
    metadata["weights"] = name
    config = json.dumps(metadata, separators=(",", ":"))
    model = f'const model = {config};\nconst wasm = "{b64encode(wasm).decode("ascii")}";\n'
    if args.project:
        (STATIC / name).write_bytes(data)
        (STATIC / "model.js").write_text(model)
    write_site(args.out, name, model, data)


if __name__ == "__main__":
    main()
