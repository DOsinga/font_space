import argparse
import base64
import json
from pathlib import Path

import torch

from embed import FontDecoder, load_font_data
from prepare import CHARS, SIZE

TRAIT_CHARS = [CHARS.index(char) for char in "HEONDUhil"]


def packed(tensor):
    return base64.b64encode(tensor.contiguous().numpy().tobytes()).decode("ascii")


def traits(shapes):
    columns = shapes.any(dim=-2).sum(dim=-1).clamp_min(1)
    rows = shapes.any(dim=-1).sum(dim=-1).clamp_min(1)
    coverage = (shapes.sum(dim=(-1, -2)) / (columns * rows)).mean(dim=-1)
    width = (columns[:, :6] / rows[:, :6]).mean(dim=-1)
    strokes = shapes[:, -3:].float()
    position = torch.arange(SIZE).float()
    count = strokes.sum(dim=(-1, -2)).clamp_min(1)
    x = (strokes * position).sum(dim=(-1, -2)) / count
    y = (strokes * position[:, None]).sum(dim=(-1, -2)) / count
    dx = position - x.unsqueeze(-1)
    dy = position - y.unsqueeze(-1)
    slant = (-(strokes * dx.unsqueeze(-2) * dy.unsqueeze(-1)).sum(dim=(-1, -2)) /
             (strokes * dy.square().unsqueeze(-1)).sum(dim=(-1, -2)).clamp_min(1)).mean(dim=-1)
    return torch.stack([coverage, width, slant], dim=-1)


def learn_axes(styles, glyphs):
    average = styles.mean(dim=0)
    _, s, axes = torch.linalg.svd(styles - average, full_matrices=False)
    scale = s / len(styles) ** 0.5
    normalized = (styles - average) @ axes.T / scale.clamp_min(1e-6)
    measured = torch.cat([traits(batch[:, TRAIT_CHARS] > 127) for batch in glyphs.split(64)])
    low, high = measured.quantile(measured.new_tensor([0.01, 0.99]), dim=0)
    measured = measured.clamp(low, high)
    standardized = (measured - measured.mean(0)) / measured.std(0).clamp_min(1e-6)
    coefficients = torch.linalg.lstsq(normalized, standardized).solution
    direction = torch.linalg.pinv(coefficients)
    direction = torch.nn.functional.normalize(direction, dim=1) * scale
    return average, direction @ axes


def quantize(layer):
    scale = layer.weight.detach().abs().amax(dim=1).clamp_min(1e-8) / 127
    weight = (layer.weight.detach() / scale[:, None]).round().to(torch.int8)
    return {"size": layer.out_features, "weights": packed(weight),
            "scale": packed(scale), "bias": packed(layer.bias.detach())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(6)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    data = load_font_data(args.data)
    if data["faces"] != checkpoint["faces"]:
        parser.error("use the same font data used for the checkpoint")
    decoder = FontDecoder()
    decoder.load_state_dict(checkpoint["decoder"])
    center, directions = learn_axes(checkpoint["styles"], data["glyphs"])
    axis_names = ("Weight", "Width", "Slant")
    with torch.no_grad():
        letters = torch.eye(len(CHARS))[TRAIT_CHARS].repeat(2, 1)
        for i, name in enumerate(axis_names):
            endpoints = torch.stack([center - 1.7 * directions[i], center + 1.7 * directions[i]])
            vectors = endpoints.repeat_interleave(len(TRAIT_CHARS), dim=0)
            predicted = decoder(torch.cat([vectors, letters], dim=1)).reshape(2, len(TRAIT_CHARS), SIZE, SIZE) > 0
            start, end = traits(predicted)[:, i]
            print(f"{name} · {start:.3f} → {end:.3f}")

    payload = {"chars": CHARS, "center": center.tolist(), "directions": directions.tolist(),
               "layers": [quantize(decoder[i]) for i in (0, 2, 4)]}
    fragment = Path(__file__).with_name("explorer.html").read_text()
    data_tag = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    rendered = fragment.replace("/* FONT_DATA */ null", data_tag, 1)
    size = len(rendered.encode())
    if size >= 1_000_000:
        raise ValueError(f"Explorer exceeds the inline budget: {size:,} bytes")
    args.output.write_text(rendered)
    print(f"Wrote {size:,} bytes to {args.output}")


if __name__ == "__main__":
    main()
