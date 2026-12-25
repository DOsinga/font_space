"""Fit the spatial decoder from scratch on the original deep-fonts split."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from embed import load_font_data
from train import select_device
from train_original import BATCH, save


def decoder(dimensions=40):
    # At 40 dimensions these widths match the parameter count of deep-fonts.
    return nn.Sequential(
        nn.Linear(dimensions + 62, 1056), nn.SiLU(),
        nn.Linear(1056, 992), nn.SiLU(),
        nn.Linear(992, 96 * 64), nn.Unflatten(1, (96, 8, 8)), nn.SiLU(),
        nn.Conv2d(96, 192, 3, padding=1), nn.PixelShuffle(2), nn.SiLU(),
        nn.Conv2d(48, 64, 3, padding=1), nn.PixelShuffle(2), nn.SiLU(),
        nn.Conv2d(16, 4, 3, padding=1, bias=False), nn.PixelShuffle(2), nn.Flatten(),
    )


@torch.no_grad()
def evaluate(net, styles, alphabet, glyphs, test):
    results = []
    for ids in test.split(BATCH):
        target = glyphs.index_select(0, ids).to(alphabet.device).flatten(1).float() / 255
        font, char = torch.stack([ids // 62, ids % 62]).to(alphabet.device)
        p = net(torch.cat([styles(font), alphabet[char]], 1)).sigmoid()
        y, t = p > 0.5, target > 0.5
        iou = (y & t).sum(1) / (y | t).sum(1).clamp_min(1)
        results.append(torch.stack([iou, (target - p).abs().mean(1), ((p >= .1) & (p <= .9)).sum(1),
                                    (p >= .1).sum(1)]))
    iou, mae, gray, visible = torch.cat(results, 1).cpu().double().mean(1).tolist()
    return dict(iou=iou, mae=mae, midtones=gray / visible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    latest = args.run / "latest.pt"
    if latest.exists() != args.resume:
        parser.error("Use --resume for an existing run, or choose an empty run directory")

    torch.manual_seed(29)
    torch.set_num_threads(6)
    device = select_device(args.device)
    glyphs = load_font_data(args.data)["glyphs"].view(-1, 64, 64)
    order = torch.from_numpy(np.random.RandomState(0).permutation(len(glyphs)))
    size = math.ceil(len(glyphs) / 10)
    test, train = order[:size], order[size:]
    alphabet = torch.eye(62, device=device)
    styles = nn.Embedding(len(glyphs) // 62, 40).to(device)
    nn.init.normal_(styles.weight, std=0.25)
    net = decoder().to(device)
    params = sum(p.numel() for p in net.parameters())
    print(f"{device} · {len(train):,} train · {len(test):,} test · {params:,} decoder parameters", flush=True)
    optimizer = torch.optim.AdamW([*styles.parameters(), *net.parameters()], lr=0.002)
    steps = math.ceil(len(train) / BATCH)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * steps, eta_min=0.0002)
    start_epoch = 0
    train_seconds = elapsed = 0.
    if args.resume:
        ck = torch.load(latest, weights_only=True, map_location="cpu")
        if ck["epochs"] != args.epochs:
            parser.error("Use the original epoch count when resuming")
        net.load_state_dict(ck["decoder"])
        styles.load_state_dict({"weight": ck["styles"]})
        optimizer.load_state_dict(ck["optimizer"])
        schedule.load_state_dict(ck["schedule"])
        start_epoch, train_seconds, elapsed = ck["epoch"], ck["train_seconds"], ck["elapsed"]
        torch.set_rng_state(ck["rng"])
        if device.type == "mps":
            torch.mps.set_rng_state(ck["mps_rng"])
        del ck
    for epoch in range(start_epoch + 1, args.epochs + 1):
        t0 = time.monotonic()
        losses = []
        pairs = train[torch.randperm(len(train))]
        for step, ids in enumerate(pairs.split(BATCH), 1):
            target = glyphs.index_select(0, ids).to(device).float().flatten(1) / 255
            font, char = torch.stack([ids // 62, ids % 62]).to(device)
            style = styles(font)
            noisy = style + torch.randn_like(style) * 0.035
            logits = net(torch.cat([noisy, alphabet[char]], 1))
            p = logits.sigmoid()
            dice = (2 * (p * target).sum(1) + 1) / (p.sum(1) + target.sum(1) + 1)
            loss = F.binary_cross_entropy_with_logits(logits, target) + 1 - dice.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.detach() * len(ids))
            if epoch == 1 and step in (100, 1000, 3000):
                print(f"{step}/{steps} · loss {loss.item():.5f} · {time.monotonic()-t0:.1f}s", flush=True)
        train_loss = torch.stack(losses).sum().item() / len(train)
        if not math.isfinite(train_loss):
            raise RuntimeError(f"Nonfinite loss at epoch {epoch}")
        train_seconds += time.monotonic() - t0
        scores = evaluate(net, styles, alphabet, glyphs, test)
        duration = time.monotonic() - t0
        elapsed += duration
        record = dict(epoch=epoch, train_loss=train_loss, seconds=duration, elapsed=elapsed,
                      train_seconds=train_seconds, **scores)
        print(f"Epoch {epoch:2}/{args.epochs} · loss {train_loss:.5f} · IoU {scores['iou']:.5f} · "
              f"MAE {scores['mae']:.5f} · {duration:.1f}s · total {elapsed:.1f}s", flush=True)
        model = dict(styles=styles.weight.detach().cpu(), decoder={k: v.cpu() for k, v in net.state_dict().items()},
                     **record)
        save(args.run / "model.pt", model)
        save(latest, dict(**model, optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                          epochs=args.epochs, rng=torch.get_rng_state(),
                          mps_rng=torch.mps.get_rng_state() if device.type == "mps" else None))
        with (args.run / "history.jsonl").open("a") as log:
            print(json.dumps(record), file=log)


if __name__ == "__main__":
    main()
