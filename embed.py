import argparse
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from prepare import CHARS, SIZE
from train import select_device

DIMENSIONS = 40


class FontDecoder(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(DIMENSIONS + len(CHARS), 192), nn.SiLU(),
                         nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, SIZE * SIZE))
        nn.init.constant_(self[-1].bias, -2)


def load_font_data(path):
    if path.suffix not in (".hdf5", ".h5"):
        return torch.load(path, map_location="cpu", weights_only=True)

    import h5py

    with h5py.File(path, "r") as source:
        fonts = source["fonts"]
        if fonts.shape[1:] != (len(CHARS), SIZE, SIZE) or fonts.dtype.name != "uint8":
            raise ValueError(f"Unexpected font data: {fonts.shape}, {fonts.dtype}")
        return {"glyphs": torch.from_numpy(fonts[:]), "faces": list(range(len(fonts)))}


def training_batches(train_chars, batch_size):
    pairs_per_face = train_chars.shape[1]
    while True:
        for pairs in torch.randperm(train_chars.numel()).split(batch_size):
            rows = pairs // pairs_per_face
            yield rows, train_chars[rows, pairs % pairs_per_face]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int)
    budget.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--edge-weight", type=float, default=0,
                        help="fraction of pixel loss focused on local target contrast")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.batch < 1 or any(n is not None and n < 1 for n in (args.steps, args.epochs)):
        parser.error("step counts, epoch counts and batch size need to be positive")
    if not 0 <= args.edge_weight <= 1:
        parser.error("--edge-weight must be between zero and one")
    device = select_device(args.device)
    torch.manual_seed(29)
    torch.set_num_threads(6)
    print(f"Loading {args.data}", flush=True)
    data = load_font_data(args.data)
    glyphs = data["glyphs"]
    faces = len(glyphs)
    partition = torch.rand(faces, len(CHARS)).argsort(dim=1)
    train_chars, test_chars = partition[:, :-8], partition[:, -8:]
    steps = args.epochs * math.ceil(train_chars.numel() / args.batch) if args.epochs else (args.steps or 18000)
    alphabet = torch.eye(len(CHARS), device=device)
    styles = nn.Embedding(faces, DIMENSIONS).to(device)
    nn.init.normal_(styles.weight, std=0.25)
    decoder = FontDecoder().to(device)
    optimizer = torch.optim.AdamW([*styles.parameters(), *decoder.parameters()], lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0002)
    repeated = []
    start = time.monotonic()
    print(f"{device} · {faces:,} font vectors · {train_chars.numel():,} training glyphs · "
          f"{sum(p.numel() for p in decoder.parameters()):,} decoder parameters", flush=True)
    for step, (rows, chars) in zip(range(1, steps + 1), training_batches(train_chars, args.batch)):
        expected = glyphs[rows, chars].to(device).flatten(1).float() / 255
        face, char = torch.stack([rows, chars]).to(device)
        style = styles(face)
        style = style + torch.randn_like(style) * 0.035
        logits = decoder(torch.cat([style, alphabet[char]], dim=1))
        prediction = logits.sigmoid()
        dice = (2 * (prediction * expected).sum(1) + 1) / (prediction.sum(1) + expected.sum(1) + 1)
        if args.edge_weight:
            target = expected.reshape(-1, 1, SIZE, SIZE)
            high = F.max_pool2d(target, kernel_size=3, stride=1, padding=1)
            low = -F.max_pool2d(-target, kernel_size=3, stride=1, padding=1)
            contrast = (high - low).flatten(1)
            pixel_loss = F.binary_cross_entropy_with_logits(logits, expected, reduction="none")
            contour_loss = ((pixel_loss * contrast).sum(1) / contrast.sum(1).clamp_min(1)).mean()
            pixel_loss = torch.lerp(pixel_loss.mean(), contour_loss, args.edge_weight)
        else:
            pixel_loss = F.binary_cross_entropy_with_logits(logits, expected)
        loss = pixel_loss + 1 - dice.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        repeated.append(loss.detach())
        if step == 1 or step % 1000 == 0 or step == steps:
            mean_loss = torch.stack(repeated).mean().item()
            if not math.isfinite(mean_loss):
                raise RuntimeError(f"Nonfinite loss at step {step}")
            print(f"step {step:>5} / {steps} · loss {mean_loss:.4f} · "
                  f"{time.monotonic() - start:.1f}s", flush=True)
            repeated.clear()

    training_seconds = time.monotonic() - start
    with torch.no_grad():
        face = torch.arange(faces).repeat_interleave(8)
        char = test_chars.flatten()
        scores = []
        for rows, chars in zip(face.split(512), char.split(512)):
            expected = glyphs[rows, chars].to(device).flatten(1) > 127
            font_ids, char_ids = torch.stack([rows, chars]).to(device)
            prediction = decoder(torch.cat([styles(font_ids), alphabet[char_ids]], dim=1)) > 0
            scores.append(((prediction & expected).sum(1) / (prediction | expected).sum(1).clamp_min(1)).cpu())
        iou = torch.cat(scores).mean().item()
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"decoder": decoder.cpu().state_dict(), "styles": styles.weight.detach().cpu(),
                "faces": data["faces"], "iou": iou, "training_seconds": training_seconds,
                "steps": steps, "edge_weight": args.edge_weight}, args.checkpoint)
    print(f"{len(face):,} held-out glyphs · foreground IoU {iou:.3f} · {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
