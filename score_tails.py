"""Check Q-tail ranking across thresholds and show examples of changes in each direction."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image, ImageDraw

from compare_original import CACHE, dilate, font, load
from paired import GlyphDecoder, split_data
from prepare import CHARS
from score_paired import LABELS, tail_changes, tail_counts, tail_summary


def ranking(p, positive, ink_budget):
    order = np.argsort(-p)
    score, label = p[order], positive[order]
    last = np.r_[np.flatnonzero(score[1:] != score[:-1]), len(score) - 1]
    hits = np.cumsum(label)[last]
    ap = np.dot(np.diff(np.r_[0, hits]), hits / (last + 1)) / hits[-1]
    found = label[:ink_budget].sum()
    return dict(average_precision=ap, ink_budget=int(ink_budget),
                equal_ink_iou=found / (ink_budget + hits[-1] - found),
                equivalent_threshold=float(score[ink_budget - 1]))


def draw_examples(output, ids, actual, predictions, counts, unique):
    a, b = counts["control"].T, counts["pairs"].T
    ink = predictions["control"] > .5
    truth = actual > .5
    overlap = (truth & ink).sum((1, 2)) / np.maximum((truth | ink).sum((1, 2)), 1)
    eligible = unique & (overlap >= .65) & (a[3] >= 25)
    rng = np.random.default_rng(116)
    groups = [("Recovered tail ink", (a[2] >= 8) & (a[0] == 0) & (b[0] >= 4)),
              ("Extra ink", (a[2] < 8) & (a[1] < 8) & (b[1] >= 8))]
    width, height = 1250, 530
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((22, 16), "What changes when the model learns the difference between O and Q", "#1a283c", font(27, True))
    draw.text((22, 57), "Selected examples from fonts without a close match. All three rows use the same 50% ink threshold.",
              "#465c74", font(18))
    rows = [("Actual Q", truth), ("Control", ink), ("Paired loss", predictions["pairs"] > .5)]
    for i, (label, _) in enumerate(rows):
        draw.text((22, 181 + 125*i), label, "#1a283c", font(19, True), anchor="lm")
    picked = {}
    for g, (label, subset) in enumerate(groups):
        pool = np.flatnonzero(eligible & subset)
        picks = rng.choice(pool, size=min(4, len(pool)), replace=False)
        picked[label] = dict(pool=len(pool), faces=ids[picks].tolist())
        x0 = 187 + 534*g
        draw.text((x0+250, 103), label, "#126656" if not g else "#99422e", font(19, True), anchor="mm")
        for j, k in enumerate(picks):
            for i, (_, tiles) in enumerate(rows):
                tile = Image.fromarray(255 - np.rint(tiles[k]*255).astype(np.uint8))
                image.paste(tile.resize((122, 122), Image.Resampling.NEAREST), (x0 + 127*j, 120 + 125*i))
    draw.line((699, 94, 699, 490), "#d8dfe6", 2)
    draw.text((22, 505), "The tail test counts ink near the bottom of the Q beyond the outline of the same font’s O.",
              "#465c74", font(16))
    image.save(output / "tail-changes.png")
    return picked


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("benchmarks", type=Path)
    parser.add_argument("--source", type=Path, default=Path("runs/spatial-matched/model.pt"))
    parser.add_argument("--data", type=Path, default=CACHE / "bernhardsson-fonts.hdf5")
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = args.benchmarks / "results"
    output.mkdir(exist_ok=True, parents=True)
    q = CHARS.index("Q")
    with h5py.File(args.data) as h5:
        data = h5["fonts"]
        test = split_data(len(data))[2]
        ids = np.sort(test[test % 62 == q].numpy() // 62)
        o = np.stack([data[i, CHARS.index("O")] for i in ids]) > 127
        actual = np.stack([data[i, q] for i in ids]).astype(np.float32) / 255
    unique = np.load(args.benchmarks / "unique/unique.npy")[ids]
    row = np.arange(64)[None, :, None]
    region = ~dilate(dilate(o)) & (row >= (row * o).max((1, 2), keepdims=True)-8)
    valid = ((region & (actual > .5)).sum((1, 2)) >= 8) & (o.sum((1, 2)) >= 25)
    predictions, counts, report = {}, {}, {}
    for name in LABELS:
        ck = load(args.source if name == "baseline" else args.run / name / "model.pt")
        if name != "baseline":
            assert ck["epoch"] == ck["epochs"]
        net = GlyphDecoder(ck).eval()
        x = torch.cat([ck["styles"][ids], torch.eye(62)[q].expand(len(ids), -1)], dim=1)
        p = torch.cat([net(batch).sigmoid() for batch in x.split(256)]).numpy().reshape(-1, 64, 64)
        predictions[name] = p
        counts[name] = tail_counts(p > .5, actual > .5, o)
    for name, p in predictions.items():
        report[name] = {}
        for key, keep in [("full", np.ones(len(ids), bool)), ("unique", unique)]:
            mask = region & (valid & keep)[:, None, None]
            metrics = tail_summary(counts[name][keep])
            budget = np.count_nonzero(predictions["pairs"][mask] > .5)
            metrics.update(ranking(p[mask], actual[mask] > .5, budget))
            if name in ("pairs", "film", "both"):
                metrics["vs_control"] = tail_changes(counts["control"][keep], counts[name][keep])
            report[name][key] = metrics
        print(name, json.dumps(report[name]), flush=True)
    report["examples"] = draw_examples(output, ids, actual, predictions, counts, unique)
    (output / "tails.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
