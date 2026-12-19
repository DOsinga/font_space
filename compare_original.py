"""Evaluate raw glyphs on the original test split, or its intersection with the spatial model test set."""

import argparse
import gzip
import json
import math
import pickle
import string
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn


CACHE = Path.home() / "Library/Caches/font-completion"
CHARS = string.ascii_uppercase + string.ascii_lowercase + string.digits
SAMPLE = "AQRSWagq27Qj"
FACES = {"Serif": 24776, "Sans": 3406, "Italic": 24323}
WORDS = "Hamburgefontsiv Qq"
LABELS = ["Source", "Bernhardsson", "Mac reproduction", "Spatial decoder"]


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def test_glyphs(data, shared):
    n = 56443 * 62
    test = torch.zeros(n, dtype=torch.bool)
    test[np.random.RandomState(0).permutation(n)[:math.ceil(n * .1)]] = True
    mask = test.view(-1, 62)
    if shared:
        order = torch.rand(56443, 62, generator=torch.Generator().manual_seed(29)).argsort(1)
        mask &= order.argsort(1) >= 54
    face, char = torch.where(mask)
    truth = torch.empty(len(face), 64, 64, dtype=torch.uint8)
    for i in range(0, len(data), 512):
        lo, hi = torch.searchsorted(face, torch.tensor([i, i + 512])).tolist()
        truth[lo:hi] = torch.from_numpy(data[i:i + 512])[face[lo:hi] - i, char[lo:hi]]
    return face, char, truth


class ArrayState:
    def __init__(self, *args):
        self.args = args

    def __setstate__(self, state):
        self.state = state


class ArrayReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}:
            return ArrayState
        raise pickle.UnpicklingError(f"Unknown pickle global {module}.{name}")


def dense():
    layers = []
    for size in (102, 1024, 1024, 1024):
        layers.extend([nn.Linear(size, 1024), nn.LeakyReLU(.01)])
    return nn.Sequential(*layers, nn.Linear(1024, 4096))


def models(args, checkpoint):
    with gzip.open(args.original, "rb") as stream:
        values = ArrayReader(stream, encoding="latin1").load()

    def array(key, shape):
        version, size, dtype, fortran, raw = values[key].state
        if version != 1 or size != shape or dtype.args[0] != "f4" or dtype.state[1] != "<" or fortran:
            raise ValueError(f"Unexpected array format for {key}")
        return torch.from_numpy(np.frombuffer(raw.encode("latin1"), dtype="<f4").copy().reshape(size))

    net = dense()
    for i, layer in enumerate(net[::2]):
        prefix = f"dense_{i}" if i < 4 else "output_sigmoid"
        layer.weight.copy_(array(prefix + ".W", (layer.in_features, layer.out_features)).T)
        layer.bias.copy_(array(prefix + ".b", (layer.out_features,)))
    yield net, array("input_font_bottleneck.W", (56443, 40))
    net = dense()
    net.load_state_dict(checkpoint["decoder"])
    yield net, checkpoint["styles"]
    if args.matched:
        from train_spatial import decoder

        matched = load(args.matched)
        net = decoder()
        net.load_state_dict(matched["decoder"])
        if sum(p.numel() for p in net.parameters()) != sum(v.numel() for v in checkpoint["decoder"].values()):
            raise ValueError("The decoder parameter counts differ")
        yield net, matched["styles"]
        return
    if not args.spatial:
        return
    net = nn.Sequential(
        nn.Linear(102, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
        nn.Linear(256, 2048), nn.Unflatten(1, (32, 8, 8)), nn.SiLU(),
        nn.Conv2d(32, 96, 3, padding=1), nn.PixelShuffle(2), nn.SiLU(),
        nn.Conv2d(24, 64, 3, padding=1), nn.PixelShuffle(2), nn.SiLU(),
        nn.Conv2d(16, 4, 3, padding=1), nn.PixelShuffle(2), nn.Flatten())
    net.load_state_dict(load(args.spatial))
    yield net, load(args.baseline)["styles"]


def dilate(a):
    h = a.copy()
    h[:, 1:] |= a[:, :-1]
    h[:, :-1] |= a[:, 1:]
    v = h.copy()
    v[:, :, 1:] |= h[:, :, :-1]
    v[:, :, :-1] |= h[:, :, 1:]
    return v


def score(net, styles, face, char, truth, reference_o, picks, device):
    net.eval().to(device)
    inputs = torch.cat([styles[face], torch.eye(62)[char]], 1)
    iou, tails = [], []
    edge_hits = edge_count = truth_hits = truth_count = gray = visible = blanks = eligible = 0
    error = 0.
    images = np.empty((len(picks), 64, 64), np.uint8)
    for i in range(0, len(face), 512):
        block = slice(i, i + 512)
        p = net(inputs[block].to(device)).sigmoid().cpu().numpy().reshape(-1, 64, 64)
        t = truth[block].numpy().astype(np.float32) / 255
        y, g = p > .5, t > .5
        union = (y | g).sum((1, 2))
        iou.extend((y & g).sum((1, 2)) / np.maximum(union, 1))
        error += np.abs(p - t).sum(dtype=np.float64)
        gray += np.count_nonzero((p >= .1) & (p <= .9))
        visible += np.count_nonzero(p >= .1)
        has_ink = g.sum((1, 2)) >= 8
        eligible += np.count_nonzero(has_ink)
        blanks += np.count_nonzero(has_ink & ~y.any((1, 2)))
        edge, actual = y & dilate(~y), g & dilate(~g)
        edge_hits += np.count_nonzero(edge & dilate(actual))
        edge_count += np.count_nonzero(edge)
        truth_hits += np.count_nonzero(actual & dilate(edge))
        truth_count += np.count_nonzero(actual)
        tails.append(y[char[block].numpy() == CHARS.index("Q")])
        selected = (picks >= i) & (picks < i + len(p))
        images[selected] = np.rint(p[picks[selected] - i] * 255).astype(np.uint8)
    precision = edge_hits / max(1, edge_count)
    recall = truth_hits / max(1, truth_count)
    q = truth[char == CHARS.index("Q")].numpy() > 127
    o = reference_o > 127
    row = np.arange(64)[None, :, None]
    region = ~dilate(dilate(o)) & (row >= (row * o).max((1, 2), keepdims=True) - 8)
    good = ((region & q).sum((1, 2)) >= 8) & (o.sum((1, 2)) >= 25)
    target, estimated = (region & q)[good], (region & np.concatenate(tails))[good]
    hit = (target & estimated).sum((1, 2))
    metrics = dict(iou=float(np.mean(iou)), mae=float(error / truth.numel()),
                   midtones=gray / max(1, visible), blank=int(blanks), ink_bearing=int(eligible),
                   contour_match=(edge_hits + truth_hits) / max(1, edge_count + truth_count),
                   contour_f1=2 * precision * recall / max(1e-10, precision + recall),
                   eligible_q=len(hit), q_tail_iou=float(hit.sum() / max(1, (target | estimated).sum())),
                   q_tail_recall=float(hit.sum() / max(1, target.sum())), q_tail_misses=int((hit == 0).sum()))
    return metrics, images


def font(size, bold=False):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    path = Path("/System/Library/Fonts/Supplemental") / name
    return ImageFont.truetype(path, size) if path.exists() else ImageFont.load_default(size=size)


def sheet(rows, title, labels=None):
    width = max(line.shape[1] for _, line in rows) + 205
    top = 74 if labels else 49
    image = Image.new("RGB", (width, top + len(rows) * 78 + 12), "white")
    draw = ImageDraw.Draw(image)
    draw.text((18, 12), title, "#19283c", font(20, True))
    if labels:
        for i, char in enumerate(labels):
            draw.text((215 + i * 74, 56), char, "#364965", font(15, True), anchor="mm")
    for i, (name, line) in enumerate(rows):
        y = top + i * 78
        draw.line((18, y, width - 18, y), fill="#c6d0dc" if name == LABELS[0] else "#e1e7ef")
        color = "#006c63" if name == LABELS[2] else "#19283c"
        draw.text((18, y + 39), name, color, font(16, True), anchor="lm")
        image.paste(Image.fromarray(255 - line), (183, y + 7))
    return image


def render(heldout, specimens, output):
    rows = [(label, np.hstack([np.pad(tile, ((0, 0), (0, 10))) for tile in tiles]))
            for label, tiles in zip(LABELS, heldout)]
    sheet(rows, "Same held-out glyphs at 64 × 64 pixels", SAMPLE).save(output / "heldout.png")
    rows = []
    for i, (kind, face) in enumerate(FACES.items()):
        offsets = []
        x = 0
        for j, glyph in enumerate(specimens[0][i]):
            columns = np.flatnonzero(glyph.max(0) > 66)
            left, right = int(columns[0]), int(columns[-1])
            x += 16 if j == WORDS.index(" ") else 0
            offsets.append(x - left)
            x += right - left + 6
        offsets = np.array(offsets) - min(offsets)
        for label, sample in zip(LABELS, specimens):
            line = np.zeros((64, max(offsets) + 64), np.uint8)
            for start, tile in zip(offsets, sample[i]):
                region = line[:, start:start + 64]
                np.maximum(region, tile, out=region)
            rows.append((f"{kind} · {face}" if label == "Source" else label, line))
    sheet(rows, "Three known faces, including training glyphs").save(output / "specimens.png")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data", type=Path, default=CACHE / "bernhardsson-fonts.hdf5")
    parser.add_argument("--original", type=Path, default=CACHE / "erikbern-model.pickle.gz")
    parser.add_argument("--baseline", type=Path, default=Path("runs/full-embedding/model.pt"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--spatial", type=Path, help="Include the small spatial decoder on the shared holdout")
    group.add_argument("--matched", type=Path, help="Include the equal-sized spatial decoder on the full holdout")
    args = parser.parse_args()
    checkpoint = load(args.checkpoint)
    torch.set_num_threads(4)
    letters = [CHARS.index(c) for c in WORDS if c != " "]
    with h5py.File(args.data, "r") as source:
        data = source["fonts"]
        face, char, truth = test_glyphs(data, args.spatial is not None)
        q_faces = face[char == CHARS.index("Q")].tolist()
        reference_o = np.stack([data[i, CHARS.index("O")] for i in q_faces])
        specimens = [np.stack([data[i][letters] for i in FACES.values()])]
    rng = np.random.default_rng(16)
    picks = np.array([rng.choice(np.flatnonzero(char.numpy() == CHARS.index(c))) for c in SAMPLE])
    heldout = [truth[picks].numpy()]
    results = dict(glyph_count=len(face), epoch=checkpoint["epoch"], sample=SAMPLE,
                   split="shared" if args.spatial else "original",
                   sample_faces=face[picks].tolist(), specimen_faces=FACES)
    if args.matched:
        LABELS[-1] = "Matched spatial"
        results["spatial_epoch"] = load(args.matched)["epoch"]
    for name, (net, styles) in zip(LABELS[1:], models(args, checkpoint)):
        metrics, sample = score(net, styles, face, char, truth, reference_o, picks, args.device)
        heldout.append(sample)
        x = torch.cat([styles[list(FACES.values())].repeat_interleave(len(letters), 0),
                       torch.eye(62)[letters].repeat(len(FACES), 1)], 1)
        specimen = net(x.to(args.device)).sigmoid().cpu().view(len(FACES), -1, 64, 64)
        specimens.append((specimen * 255).round().byte().numpy())
        results[name] = metrics
        print(name, json.dumps(metrics), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    render(heldout, specimens, args.output)


if __name__ == "__main__":
    main()
