"""Calibrate ink IoU on the exact same 49 external faces and 50 unknown characters."""
import argparse
import base64
import gzip
import json
from pathlib import Path
import re

import h5py
import numpy as np
import torch

from compare_original import CACHE, load
from encoder import training_mask
from prepare import CHARS


def overlap(predicted, actual):
    return (predicted & actual).sum(-1) / (predicted | actual).sum(-1).clamp_min(1)


def other_fonts(predicted, actual):
    # All ordered pairs of distinct fonts, holding the requested character fixed.
    a = predicted.float().transpose(0, 1)
    b = actual.float().transpose(0, 1)
    intersection = a @ b.transpose(1, 2)
    union = a.sum(-1, keepdim=True) + b.sum(-1).unsqueeze(1) - intersection
    scores = intersection / union.clamp_min(1)
    scores.diagonal(dim1=1, dim2=2).zero_()
    return (scores.sum(1) / (len(actual) - 1)).T


def typical_letters(path):
    with h5py.File(path) as source:
        fonts = source["fonts"]
        mask = training_mask(len(fonts))
        total = torch.zeros(len(CHARS), 4096, dtype=torch.float64)
        for start in range(0, len(fonts), 256):
            section = slice(start, start + 256)
            glyphs = torch.from_numpy(fonts[section]).flatten(2)
            glyphs.masked_fill_(~mask[section, :, None], 0)
            total += glyphs.sum(0, dtype=torch.float32)
    return total / (255 * mask.sum(0)[:, None])


def viewer(path, data, report, truth, mean, rng):
    labels = {"published": "Bernhardsson", "pairs": "Font Space", "direct": "Transformer",
              "adv": "Adversarial", "joint": "Joint training", "control": "Joint control",
              "adversarial": "Joint adversarial", "flow": "Flow matching"}
    labels = {key: labels.get(key, key) for key in data["predictions"]}
    means = {key: report[key]["matched"] for key in labels}
    masks = {key: value.flatten(2) > 127 for key, value in data["predictions"].items()}
    if "direct" in masks:
        masks["wrong"] = masks["direct"].roll(1, 0)
        labels["wrong"] = "Wrong font"
        means["wrong"] = report["direct"]["wrong_style"]
    masks["actual"] = truth
    masks["average"] = (mean > .5).expand_as(truth)
    masks["random"] = rng.permuted(truth.numpy(), axis=-1)
    labels.update(average="Average letter", random="Random ink")
    means.update(average=report["training_mean"], random=report["random_pixels"])
    family_names = [re.sub(r"(?<=[a-z])(?=[A-Z])", " ", re.split(r"[-\[]", f)[0]) for f in data["faces"]]
    q = data["targets"].index("Q")
    model = "joint" if "joint" in masks else next(iter(labels))
    start = int((overlap(masks[model][:, q], truth[:, q]) - means[model]).abs().argmin())
    encoded = {name: base64.b64encode(gzip.compress(np.packbits(values, axis=-1).tobytes())).decode()
               for name, values in masks.items()}
    payload = dict(labels=labels, masks=encoded, families=family_names, chars=data["targets"],
                   means=means, start=start, model=model)
    template = Path(__file__).with_name("web").joinpath("overlap.html").read_text()
    path.write_text(template.replace("__BENCHMARK__", json.dumps(payload).replace("<", "\\u003c")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--data", type=Path, default=CACHE / "bernhardsson-fonts.hdf5")
    args = parser.parse_args()
    torch.set_num_threads(5)
    data = load(args.predictions)
    chars = [CHARS.index(c) for c in data["targets"]]
    truth = data["glyphs"][:, chars].flatten(2) > 127
    counts = truth.sum(2).numpy()
    rng = np.random.default_rng(42)
    # A uniform shuffle preserves each character's exact ink area.
    hits = rng.hypergeometric(counts, 4096 - counts, counts, size=(1000, *counts.shape))
    random = (hits / (2 * counts - hits).clip(min=1)).mean(0)
    report = dict(glyphs=counts.size, ink_fraction=float(counts.mean() / 4096),
                  random_pixels=float(random.mean()), other_real=float(other_fonts(truth, truth).mean()))
    for name, images in data["predictions"].items():
        predicted = images.flatten(2) > 127
        matched = overlap(predicted, truth)
        wrong = other_fonts(predicted, truth)
        gain = (matched - wrong).mean(1)
        report[name] = dict(matched=float(matched.mean()), wrong_style=float(wrong.mean()),
                            gain=float(gain.mean()), wins=int((gain > 0).sum()))
    print(json.dumps(report, indent=2), flush=True)
    mean = typical_letters(args.data)[chars]
    report["training_mean"] = float(overlap(mean > .5, truth).mean())
    print("Mean training glyph", report["training_mean"])
    args.predictions.with_name("chance.json").write_text(json.dumps(report, indent=2) + "\n")
    viewer(args.predictions.with_name("overlap.html"), data, report, truth, mean, rng)


if __name__ == "__main__":
    main()
