"""Check which reference characters can be recovered from a frozen font encoder."""
import argparse
import json
from pathlib import Path

import h5py
import torch

from compare_original import CACHE, load
from encoder import FontEncoder, sample_chars, training_mask
from prepare import CHARS
from score_encoder import encode, retrieval
from train import select_device


TRAIN, TEST = 10_000, 4_000


def views(path):
    rng = torch.Generator().manual_seed(765)
    with h5py.File(path) as source:
        fonts = source["fonts"]
        mask = training_mask(len(fonts))
        blocks = torch.randperm(len(fonts) // 250, generator=rng)[:(TRAIN + TEST) // 250] * 250
        rows = (blocks[:, None] + torch.arange(250)).flatten()
        ids = sample_chars(mask, rows, 16, rng)
        assert mask[rows[:, None], ids].all()
        images = torch.empty(len(rows), 16, 64, 64, dtype=torch.uint8)
        for start, batch, chars in zip(blocks.tolist(), images.split(250), ids.split(250)):
            data = torch.from_numpy(fonts[start:start + 250])
            batch.copy_(data[torch.arange(250)[:, None], chars])
    assert len(rows) == TRAIN + TEST
    order = torch.randperm(len(rows), generator=rng)
    return images[order].view(-1, 8, 64, 64), ids[order].view(-1, 8)


def probe(styles, ids):
    labels = torch.zeros(len(ids), len(CHARS)).scatter_(1, ids, 1)
    train = styles[:TRAIN * 2]
    x = (styles - train.mean(0)) / train.std(0).clamp_min(1.e-6)
    train, test = x.split([TRAIN * 2, TEST * 2])
    weights = torch.linalg.solve(train.T @ train + 10 * torch.eye(40), train.T @ labels[:len(train)])
    guesses = (test @ weights).topk(8, dim=1).indices
    correct = labels[len(train):].gather(1, guesses)
    return correct.view(TEST, 2, 8).mean((1, 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--encoder", action="append", required=True, metavar="NAME=CHECKPOINT")
    parser.add_argument("--data", type=Path, default=CACHE / "bernhardsson-fonts.hdf5")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(5)
    device = select_device(args.device)
    inputs = views(args.data)
    results, scores, comparisons = {}, {}, {}
    for item in args.encoder:
        name, path = item.split("=", 1)
        encoder = FontEncoder()
        encoder.load_state_dict(load(path)["encoder"])
        styles = encode(encoder.to(device).eval(), inputs, device)
        accuracy = probe(styles, inputs[1])
        first, second = styles[TRAIN * 2:].view(TEST, 2, 40).unbind(1)
        results[name] = dict(top8=float(accuracy.mean()), retrieval=retrieval(first, second))
        for other, values in scores.items():
            diff = accuracy - values
            comparisons[f"{name} vs {other}"] = dict(difference=float(diff.mean()),
                                                     ci95_half_width=1.96 * float(diff.std()) / TEST ** .5)
        scores[name] = accuracy
        print(name, results[name], flush=True)
    report = dict(train_faces=TRAIN, test_faces=TEST, chance_top8=8/len(CHARS), chance_retrieval=1/TEST,
                  models=results, top8_differences=comparisons)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "probe.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
