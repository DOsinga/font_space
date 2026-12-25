"""Fit a conditional residual flow on the paired decoder's eight-reference predictions."""
import argparse
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from compare_original import CACHE, load
from embed import load_font_data
from encoder import FontEncoder, sample_chars, training_mask
from font_model import REFERENCES, block
from paired import GlyphDecoder
from prepare import CHARS, SIZE
from train import select_device
from train_original import save


NOISE = .18


class GlyphFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.letters = nn.Embedding(len(CHARS), 16)
        self.film = nn.Sequential(nn.Linear(40 + 16 + 3, 128), nn.SiLU(), nn.Linear(128, 2 * (24 + 64)))
        self.down32 = block(8, 24)
        self.down16 = block(24, 48, 2)
        self.down8 = block(48, 64, 2)
        self.middle = nn.Sequential(block(64, 64), block(64, 64))
        self.up16 = block(64 + 48, 48)
        self.up32 = block(48 + 24, 24)
        self.output = nn.Conv2d(24, 4, 3, padding=1)

    def forward(self, residual, t, base, styles, ids):
        angle = math.pi * t
        inputs = torch.cat([styles, self.letters(ids), t, angle.sin(), angle.cos()], 1)
        scale32, shift32, scale8, shift8 = self.film(inputs)[:, :, None, None].split((24, 24, 64, 64), 1)
        pair = torch.stack([residual, 2 * base - 1], 1).view(-1, 2, SIZE, SIZE)
        x32 = self.down32(F.pixel_unshuffle(pair, 2)) * (1 + scale32) + shift32
        x16 = self.down16(x32)
        x8 = self.down8(x16) * (1 + scale8) + shift8
        x8 = x8 + self.middle(x8)
        x16 = self.up16(torch.cat([F.interpolate(x8, scale_factor=2), x16], 1))
        x32 = self.up32(torch.cat([F.interpolate(x16, scale_factor=2), x32], 1))
        return F.pixel_shuffle(self.output(x32), 2).flatten(1)


@torch.no_grad()
def sample_flow(flow, base, styles, ids, noise, steps=8):
    residual = noise
    for step in range(steps):
        t = base.new_full((len(base), 1), step / steps)
        residual = residual + flow(residual, t, base, styles, ids) / steps
    return (base + NOISE * residual).clamp(0, 1)


@torch.no_grad()
def training_examples(encoder, glyphs, count, device):
    rng = torch.Generator().manual_seed(416)
    n = len(glyphs)
    passes = math.ceil(count / n)
    mask = training_mask(n)
    if REFERENCES + passes > mask.sum(1).min():
        raise ValueError("Too many targets per font for disjoint training examples")
    chars = sample_chars(mask, torch.arange(n), REFERENCES + passes, rng)
    vectors = []
    for rows in torch.arange(n).split(128):
        refs = chars[rows, :REFERENCES]
        images = glyphs[rows[:, None], refs].to(device).float() / 255
        vectors.append(encoder(images, refs.to(device)))
    faces = torch.cat([torch.randperm(n, generator=rng) for _ in range(passes)])[:count]
    ids = chars[faces, REFERENCES + torch.arange(count) // n]
    return torch.cat(vectors), faces, ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--data", type=Path, default=CACHE / "bernhardsson-fonts.hdf5")
    parser.add_argument("--decoder", type=Path, default=Path("runs/paired-film/pairs/model.pt"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    path = args.run / "model.pt"
    if path.exists() != args.resume:
        parser.error("Use --resume for an existing run, or choose an empty run directory")

    start = time.monotonic()
    torch.manual_seed(86)
    torch.set_num_threads(5)
    device = select_device(args.device)
    encoder = FontEncoder()
    encoder.load_state_dict(load(args.encoder)["encoder"])
    encoder.eval().to(device)
    decoder = GlyphDecoder(load(args.decoder)).requires_grad_(False).eval().to(device)
    alphabet = torch.eye(len(CHARS), device=device)
    flow = GlyphFlow().to(device)
    optimizer = torch.optim.AdamW(flow.parameters(), lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=.00003)
    rng = torch.Generator().manual_seed(315)
    config = dict(encoder=str(args.encoder), decoder=str(args.decoder), data=str(args.data),
                  steps=args.steps, batch=args.batch)
    first = 0
    elapsed = 0.
    if args.resume:
        ck = load(path)
        if ck["config"] != config:
            parser.error("Resume with the original input paths, batch size and step count")
        first, elapsed = ck["step"], ck["elapsed"]
        flow.load_state_dict(ck["flow"])
        optimizer.load_state_dict(ck["optimizer"])
        schedule.load_state_dict(ck["schedule"])
        rng.set_state(ck["rng"])

    glyphs = load_font_data(args.data)["glyphs"]
    styles, faces, chars = training_examples(encoder, glyphs, args.steps * args.batch, device)
    print(f"{device} · {len(glyphs):,} fonts · {len(faces):,} targets · "
          f"encoded in {time.monotonic()-start:.1f}s", flush=True)
    losses = []
    for step in range(first + 1, args.steps + 1):
        batch = slice((step - 1) * args.batch, step * args.batch)
        rows, ids = faces[batch], chars[batch]
        target = glyphs[rows, ids].to(device).flatten(1).float() / 255
        style, ids = styles[rows.to(device)], ids.to(device)
        base = decoder(torch.cat([style, alphabet[ids]], 1)).sigmoid()
        noise = torch.randn(target.shape, generator=rng).to(device)
        t = torch.rand(len(rows), 1, generator=rng).to(device)
        residual = (target - base) / NOISE
        velocity = flow(torch.lerp(noise, residual, t), t, base, style, ids)
        loss = F.mse_loss(velocity, residual - noise)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        losses.append(loss.detach())

        if step == first + 1 or step % 500 == 0 or step == args.steps:
            mse = torch.stack(losses).mean().item()
            if not math.isfinite(mse):
                raise RuntimeError(f"Nonfinite loss at step {step}")
            seconds = elapsed + time.monotonic() - start
            print(f"Flow {step}/{args.steps} · MSE {mse:.5f} · {seconds:.1f}s", flush=True)
            losses.clear()
            save(path, dict(flow=flow.state_dict(), step=step, elapsed=seconds, config=config,
                            optimizer=optimizer.state_dict(), schedule=schedule.state_dict(), rng=rng.get_state()))


if __name__ == "__main__":
    main()
