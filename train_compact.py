"""Run from the font-completion directory. Pass --train to repeat the three-epoch experiment."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from compare_q import compare
from embed import load_font_data, training_batches
from prepare import CHARS
from train import select_device


def decoder():
    return nn.Sequential(
        nn.Linear(102, 256), nn.SiLU(),
        nn.Linear(256, 256), nn.SiLU(),
        nn.Linear(256, 2048), nn.Unflatten(1, (32, 8, 8)), nn.SiLU(),
        nn.Conv2d(32, 96, 3, padding=1), nn.PixelShuffle(2), nn.SiLU(),
        nn.Conv2d(24, 64, 3, padding=1), nn.PixelShuffle(2), nn.SiLU(),
        nn.Conv2d(16, 4, 3, padding=1), nn.PixelShuffle(2), nn.Flatten(),
    )


def fit(net, styles, data, train_chars, *, fine_tune=False, outline=False):
    device = styles.device
    letters = torch.eye(62, device=device)
    steps = math.ceil(train_chars.numel() / 512) * (1 if fine_tune else 2)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.00045 if fine_tune else 0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.00005 if fine_tune else 0.0002)
    torch.manual_seed(122 if fine_tune else 87)
    for step, (rows, chars) in zip(range(1, steps + 1), training_batches(train_chars, 512)):
        target = data[rows, chars].to(device).float().flatten(1) / 255
        rows, chars = torch.stack([rows, chars]).to(device)
        style = styles[rows]
        noisy = style + torch.randn_like(style) * 0.035
        logits = net(torch.cat([noisy, letters[chars]], 1))
        p = logits.sigmoid()
        dice = (2 * (p * target).sum(1) + 1) / (p.sum(1) + target.sum(1) + 1)
        bce = F.binary_cross_entropy_with_logits(logits, target)
        if outline:
            y = target.view(-1, 1, 64, 64)
            contrast = (F.max_pool2d(y, 3, 1, 1) + F.max_pool2d(-y, 3, 1, 1)).flatten(1)
            error = (p - target).abs()
            contour = ((error * contrast).sum(1) / contrast.sum(1).clamp_min(1)).mean()
            loss = 0.15 * bce + 1.5 * error.mean() + 0.5 * contour + 1 - dice.mean()
        else:
            loss = bce + 1 - dice.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 2000 == 0 or step == steps:
            print(f"{step}/{steps}  loss {loss.item():.4f}", flush=True)


@torch.no_grad()
def evaluate(net, styles, data, test):
    device = styles.device
    letters = torch.eye(62, device=device)
    rows = torch.arange(len(styles)).repeat_interleave(8)
    chars = test.flatten()
    n = len(styles) * 62
    original = torch.zeros(n, dtype=torch.bool)
    original[np.random.RandomState(0).permutation(n)[:math.ceil(n * 0.1)]] = True
    common = original[rows * 62 + chars]
    scores = []
    for r, c in zip(rows.split(512), chars.split(512)):
        target = data[r, c].to(device).float().flatten(1) / 255
        r, c = torch.stack([r, c]).to(device)
        z = net(torch.cat([styles[r], letters[c]], 1))
        ink, actual = z > 0, target > 0.5
        iou = (ink & actual).sum(1) / (ink | actual).sum(1).clamp_min(1)
        stats = [iou]
        for contrast in (1, 1.5):
            p = (contrast * z).sigmoid()
            stats.extend([(target - p).abs().mean(1), ((p >= 0.1) & (p <= 0.9)).sum(1), (p >= 0.1).sum(1)])
        scores.append(torch.stack(stats, 1).cpu())
    all_scores = torch.cat(scores).double()
    for sample in (all_scores, all_scores[common]):
        iou, mae, gray, visible, adj_mae, adj_gray, adj_visible = sample.mean(0).tolist()
        print(f"{len(sample):,} glyphs  IoU {iou:.5f}  MAE {mae:.5f}  midtones {gray/visible:.2%}"
              f"  at 1.5x contrast  MAE {adj_mae:.5f}  midtones {adj_gray/adj_visible:.2%}")
    f1, tail_iou, recall = compare(net, styles, data, rows[chars == CHARS.index("Q")], device)
    print(f"Q outline F1 {f1:.5f}  tail IoU {tail_iou:.5f}  tail recall {recall:.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--data", type=Path,
                        default=Path.home() / "Library/Caches/font-completion/bernhardsson-fonts.hdf5")
    parser.add_argument("--baseline", type=Path, default=Path("runs/full-embedding/model.pt"))
    args = parser.parse_args()
    torch.set_num_threads(6)
    device = select_device("auto")
    source = torch.load(args.baseline, weights_only=True, map_location="cpu")
    styles = source["styles"].to(device)
    data = load_font_data(args.data)
    if source["faces"] != data["faces"]:
        parser.error("The font order must match the baseline's training data")
    glyphs = data["glyphs"]
    split = torch.rand(len(styles), 62, generator=torch.Generator().manual_seed(29)).argsort(1)
    train, test = split[:, :-8], split[:, -8:]
    folder = Path("runs/compact")
    torch.manual_seed(51)
    net = decoder().to(device)
    if args.train:
        folder.mkdir(parents=True, exist_ok=True)
        fit(net, styles, glyphs, train)
        torch.save(net.cpu().state_dict(), folder / "two-epochs.pt")
        net.to(device)
    for name in ("control", "outline"):
        print(name, flush=True)
        if args.train:
            net.load_state_dict(torch.load(folder / "two-epochs.pt", weights_only=True, map_location=device))
            fit(net, styles, glyphs, train, fine_tune=True, outline=name == "outline")
            torch.save(net.cpu().state_dict(), folder / f"{name}.pt")
            net.to(device)
        else:
            net.load_state_dict(torch.load(folder / f"{name}.pt", weights_only=True, map_location=device))
        evaluate(net, styles, glyphs, test)


if __name__ == "__main__":
    main()
