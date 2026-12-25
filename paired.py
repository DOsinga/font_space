"""Compare letter differences and style conditioning from one spatial checkpoint."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from distance import distance_fields
from embed import load_font_data
from prepare import CHARS
from train import select_device
from train_original import BATCH, save
from train_spatial import decoder, evaluate


PAIRS = ("OQ", "PR", "FE", "CG")
VARIANTS = ("control", "pairs", "film", "both")
DISTANCE_VARIANTS = ("sdf", "sdf-pairs")


def widen(checkpoint, dimensions):
    styles = checkpoint["styles"]
    width = styles.shape[1]
    extra = dimensions - width
    if extra < 0:
        raise ValueError("Cannot shrink an existing embedding")
    if not extra:
        return checkpoint
    weights = checkpoint["decoder"].copy()
    first = weights["0.weight"]
    # Zero coordinates preserve the old prediction. Nonzero columns give them a gradient.
    generator = torch.Generator().manual_seed(116)
    columns = torch.rand(extra, first.shape[0], generator=generator)
    columns = (2 * columns.T - 1) / math.sqrt(first.shape[1])
    weights["0.weight"] = torch.cat([first[:, :width], columns, first[:, width:]], 1)
    film = checkpoint.get("film")
    if film is not None:
        film = dict(film, weight=F.pad(film["weight"], (0, extra)))
    return dict(checkpoint, styles=F.pad(styles, (0, extra)), decoder=weights, film=film)


class GlyphDecoder(nn.Module):
    def __init__(self, checkpoint, film=False):
        super().__init__()
        self.dimensions = checkpoint["decoder"]["0.weight"].shape[1] - len(CHARS)
        self.base = decoder(self.dimensions)
        self.base.load_state_dict(checkpoint["decoder"])
        self.film = None
        if checkpoint.get("film") is not None or film:
            self.film = nn.Linear(self.dimensions, 2 * (96 + 48 + 16))
            if checkpoint.get("film") is None:
                nn.init.zeros_(self.film.weight)
                nn.init.zeros_(self.film.bias)
            else:
                self.film.load_state_dict(checkpoint["film"])

    def forward(self, x):
        if self.film is None:
            return self.base(x)
        coefficients = self.film(x[:, :self.dimensions]).split((192, 96, 32), 1)
        for i, layer in enumerate(self.base):
            if i in (6, 9, 12):
                scale, offset = coefficients[(i - 6) // 3].chunk(2, 1)
                x = x * (1 + scale[:, :, None, None]) + offset[:, :, None, None]
            x = layer(x)
        return x


def split_data(faces):
    order = np.random.RandomState(0).permutation(faces * len(CHARS))
    test = order[:math.ceil(len(order) / 10)]
    known = np.ones(len(order), dtype=bool)
    known[test] = False
    grid = np.arange(len(order)).reshape(faces, -1)
    pairs = np.concatenate([grid[:, [CHARS.index(a), CHARS.index(b)]] for a, b in PAIRS])
    pairs = pairs[known[pairs].all(1)]
    known[pairs] = False
    return pairs, np.flatnonzero(known), torch.from_numpy(test)


def batches(pairs, singles, seed):
    rng = np.random.default_rng(seed)
    num = 2 * len(pairs) + len(singles)
    steps = math.ceil(num / BATCH)
    count = len(pairs) // steps
    if num % BATCH:
        count = min(count, (num % BATCH) // 2)
    if count == 0:
        raise ValueError("Too few complete pairs per batch")
    paired = rng.permutation(pairs)
    rest = np.concatenate([singles, paired[steps * count:].ravel()])
    plan = np.empty((steps, BATCH), dtype=np.int64)
    plan[:, :2 * count] = paired[:steps * count].reshape(steps, count, 2).transpose(0, 2, 1).reshape(steps, -1)
    columns = plan[:, 2 * count:]
    columns.flat[:len(rest)] = rng.permutation(rest)
    return torch.from_numpy(plan.ravel()[:num]).split(BATCH), count


def difference_loss(p, target, n):
    predicted = p[:n] - p[n:2*n]
    actual = target[:n] - target[n:2*n]
    area = predicted.square().sum(1) + actual.square().sum(1)
    return ((predicted - actual).square().sum(1) / (area + 16)).mean()


def distance_loss(logits, field):
    target = (field.float() - 127.5) * (8 / 255)
    predicted = logits * .5
    # A saturated field only gives a lower bound on distance from the contour.
    beyond = ((field == 0) & (predicted < -4)) | ((field == 255) & (predicted > 4))
    error = F.smooth_l1_loss(predicted, target, reduction="none", beta=.5)
    return (error.masked_fill(beyond, 0) * (1 - .225 * target.abs())).mean()


def train(args, name, source, glyphs, split, device, fields=None):
    output = args.run / name
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"
    pairs, singles, test = split
    alphabet = torch.eye(62, device=device)
    styles = nn.Embedding.from_pretrained(source["styles"].clone(), freeze=False).to(device)
    net = GlyphDecoder(source, film=name in ("film", "both")).to(device)
    weight = 0.05 if name in ("pairs", "both", "sdf-pairs") else 0
    optimizer = torch.optim.AdamW([*styles.parameters(), *net.parameters()], lr=0.00035)
    steps = math.ceil((len(singles) + 2 * len(pairs)) / BATCH)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps * args.epochs, eta_min=0.00005)
    start, elapsed = 0, 0.
    if latest.exists():
        if not args.resume:
            raise FileExistsError(f"{latest} exists. Choose a new run directory or pass --resume.")
        ck = torch.load(latest, weights_only=True, map_location="cpu")
        if (ck["epochs"] != args.epochs or ck["variant"] != name or ck["source"] != str(args.source)
                or ck["styles"].shape != styles.weight.shape):
            raise ValueError("The run settings differ from the saved checkpoint")
        net.load_state_dict(GlyphDecoder(ck).state_dict())
        styles.load_state_dict({"weight": ck["styles"]})
        optimizer.load_state_dict(ck["optimizer"])
        schedule.load_state_dict(ck["schedule"])
        start, elapsed = ck["epoch"], ck["elapsed"]
        del ck
    print(name, sum(x.numel() for x in net.parameters()), "parameters", flush=True)
    for epoch in range(start + 1, args.epochs + 1):
        t0 = time.monotonic()
        torch.manual_seed(1100 + epoch)
        extra_rng = torch.Generator().manual_seed(4100 + epoch)
        plan, n = batches(pairs, singles, 900 + epoch)
        losses = []
        for step, ids in enumerate(plan, 1):
            i, j = torch.stack([ids // 62, ids % 62]).to(device)
            style = styles(i)
            # Keep the original 40 coordinates on the control run's random stream.
            noise = torch.randn_like(style[:, :40].contiguous())
            if net.dimensions > 40:
                extra = torch.randn(len(ids), net.dimensions - 40, generator=extra_rng)
                noise = torch.cat([noise, extra.to(device)], 1)
            noise[n:2*n].copy_(noise[:n])
            z = net(torch.cat([style + 0.035 * noise, alphabet[j]], 1))
            if name in DISTANCE_VARIANTS:
                field = fields.index_select(0, ids).to(device).flatten(1)
                regression = distance_loss(z, field)
            if name == "sdf":
                loss = regression
            else:
                t = glyphs.index_select(0, ids).to(device).float().flatten(1) / 255
                p = z.sigmoid()
                dice = (2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)
                loss = F.binary_cross_entropy_with_logits(z, t) + 1 - dice.mean()
                if weight:
                    loss = loss + weight * difference_loss(p, t, n)
                if name == "sdf-pairs":
                    loss = loss + .5 * regression
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.detach() * len(ids))
            if step in (100, 3000) and epoch == 1:
                print(f"{name} · step {step}/{steps} · loss {loss.item():.4f} · {time.monotonic()-t0:.1f}s", flush=True)
        loss = torch.stack(losses).sum().item() / (len(glyphs) - len(test))
        if not math.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss in {name}, epoch {epoch}")
        metrics = evaluate(net, styles, alphabet, glyphs, test)
        elapsed += time.monotonic() - t0
        record = dict(variant=name, dimensions=net.dimensions, epoch=epoch, epochs=args.epochs,
                      source=str(args.source), elapsed=elapsed,
                      loss=loss, pair_weight=weight, pairs_per_batch=n, **metrics)
        print(json.dumps(record), flush=True)
        model = dict(styles=styles.weight.detach().cpu(), decoder={k: v.cpu() for k,v in net.base.state_dict().items()},
                     film={k: v.cpu() for k,v in net.film.state_dict().items()} if net.film is not None else None, **record)
        save(output / "model.pt", model)
        save(latest, dict(**model, optimizer=optimizer.state_dict(), schedule=schedule.state_dict()))
        with (output / "history.jsonl").open("a") as log:
            print(json.dumps(record), file=log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", type=Path, default=Path("runs/spatial-matched/model.pt"))
    parser.add_argument("--variants", choices=VARIANTS + DISTANCE_VARIANTS, nargs="+", default=VARIANTS)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--dimensions", type=int, help="Expand the starting font vectors to this width")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(6)
    device = select_device(args.device)
    source = torch.load(args.source, weights_only=True, map_location="cpu")
    if args.dimensions is not None:
        source = widen(source, args.dimensions)
    glyphs = load_font_data(args.data)["glyphs"]
    if len(glyphs) != len(source["styles"]):
        parser.error("Use the original data for this checkpoint")
    split = split_data(len(glyphs))
    print(device, len(split[0]), "training pairs,", len(split[2]), "held-out letters", flush=True)
    fields = None
    if set(args.variants).intersection(DISTANCE_VARIANTS):
        start = time.monotonic()
        fields = torch.from_numpy(distance_fields(glyphs.numpy())).flatten(0, 1)
        print(f"Built distance targets in {time.monotonic()-start:.1f}s", flush=True)
    for name in args.variants:
        train(args, name, source, glyphs.flatten(0, 1), split, device, fields)


if __name__ == "__main__":
    main()
