"""Compare eight-letter predictions and interpolate their 40-dimensional font vectors."""

import argparse
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw
import torch

from compare_original import font, load
from paired import GlyphDecoder
from score_distance import render


MODELS = {
    "published": ("Bernhardsson", "Fitted style vector"),
    "pairs": ("Font Space", "Fitted style vector"),
    "direct": ("Transformer", "Eight-letter encoder"),
    "adv": ("Adversarial", "Reference classifier"),
    "joint": ("Joint training", "New encoder and decoder"),
    "control": ("Joint control", "Three extra rounds"),
    "adversarial": ("Joint adversarial", "Three extra rounds"),
    "flow": ("Flow matching", "Iterative refinement"),
}


def sheet(title, subtitle, headings, rows):
    width, left, top, height = 1360, 248, 138, 84
    step = (width - left - 32) // len(headings)
    image = Image.new("RGB", (width, top + height * len(rows) + 22), "white")
    draw = ImageDraw.Draw(image)
    ink, gray, blue = "#181a24", "#535b69", "#2c46e8"
    draw.text((32, 21), title, ink, font(31, True))
    draw.text((32, 66), subtitle, gray, font(18))
    for i, heading in enumerate(headings):
        draw.text((left + step * i + step // 2, top - 22), heading, ink, font(19, True), anchor="mm")

    for row, (label, detail, groups) in enumerate(rows):
        y = top + row * height
        draw.line((32, y, width - 32, y), "#cbd1db" if row == 0 else "#e2e5ec")
        color = blue if label == "Input" else ink
        draw.text((32, y + 18), label, color, font(20, True))
        draw.text((32, y + 47), detail, gray, font(16))
        for i, group in enumerate(groups):
            mask = Image.fromarray(np.hstack(group.numpy()))
            size = min(64, (step - 20) // len(group))
            if size < 64:
                mask = mask.resize((len(group) * size, size), Image.Resampling.LANCZOS)
            x = left + step * i + (step - mask.width) // 2
            image.paste(color, (x, y + (height - size) // 2), mask)
    return image


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--decoder", type=Path, default=Path("runs/paired-film/pairs/model.pt"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = load(args.predictions)
    output = args.predictions.parent
    order = sorted(range(len(data["families"])), key=data["families"].__getitem__)
    picks = [order[0], order[len(order) // 2], order[-1]]
    names = [re.split(r"[-\[]", data["faces"][i])[0] for i in picks]
    names = [re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name) for name in names]
    letters = "Quick"
    source = data["glyphs"][picks]
    rows = [("Input", "  ".join(data["refs"]), source[:, [data["chars"].index(c) for c in data["refs"]]]),
            ("Actual", "  ".join(letters), source[:, [data["chars"].index(c) for c in letters]])]
    ids = [data["targets"].index(c) for c in letters]
    for model, images in data["predictions"].items():
        rows.append((*MODELS.get(model, (model, "")), images[picks][:, ids]))
    sheet("Drawing missing letters from eight examples",
          "The first, middle and last families in alphabetical order. Each model sees the same eight characters.",
          names, rows).save(output / "comparison.png")

    decoder = GlyphDecoder(load(args.decoder)).eval()
    assert decoder.dimensions == 40
    chars = torch.eye(len(data["chars"]))[[data["chars"].index(c) for c in "QRy"]]
    rows = []
    for model in ("pairs", "direct", "adv"):
        if model not in data["embeddings"]:
            continue
        a, b = data["embeddings"][model][picks[:2]]
        styles = torch.lerp(a, b, torch.linspace(0, 1, 5)[:, None])
        x = torch.cat([styles.repeat_interleave(len(chars), 0), chars.repeat(5, 1)], 1)
        glyphs = render(decoder(x).reshape(-1, 64, 64), 64).reshape(5, len(chars), 64, 64)
        rows.append((*MODELS[model], (255 * glyphs).round().byte()))
    sheet("Blending two fonts in 40 dimensions",
          f"From {names[0]} to {names[1]} in equal steps. All rows use the same decoder and edge sharpening.",
          [names[0], "25%", "50%", "75%", names[1]], rows).save(output / "blends.png")


if __name__ == "__main__":
    main()
