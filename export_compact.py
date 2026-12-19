"""Export the small spatial decoder as a self-contained slider demo."""

import argparse
import json
from pathlib import Path

import torch

from compare_original import FACES, load
from embed import load_font_data
from export_explorer import learn_axes, packed
from prepare import CHARS
from train_compact import decoder


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("runs/full-embedding/model.pt"))
    args = parser.parse_args()
    torch.set_num_threads(6)
    source = load(args.baseline)
    data = load_font_data(args.data)
    if source["faces"] != data["faces"]:
        parser.error("Use the same data as the full embedding checkpoint")
    styles = source["styles"]
    average, directions = learn_axes(styles, data["glyphs"])
    centers = {"Mean": average.tolist(), **{label: styles[i].tolist() for label, i in FACES.items()}}
    net = decoder()
    net.load_state_dict(load(args.checkpoint))
    layers = []
    for layer in net:
        if not isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d)):
            continue
        w = layer.weight
        scale = w.flatten(1).abs().amax(dim=1).clamp(min=1e-8) / 127
        quantized = (w.flatten(1) / scale[:, None]).round().to(torch.int8).view_as(w)
        if w.ndim == 4:
            quantized = quantized.permute(0, 2, 3, 1)
        layers.append({"w": packed(quantized), "b": packed(layer.bias), "s": packed(scale)})
    payload = dict(layers=layers, dirs=directions.tolist(), centers=centers, chars=CHARS)
    template = Path(__file__).with_name("compact.html").read_text()
    args.output.write_text(template.replace("/* PAYLOAD */ null", json.dumps(payload, separators=(",", ":")), 1))


if __name__ == "__main__":
    main()
