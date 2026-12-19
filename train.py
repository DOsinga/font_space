import argparse
import random
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

from font_model import GlyphModel, REFERENCES, sample
from prepare import CHARS, SIZE


def select_device(requested):
    if requested == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(requested)


def split_families(families, seed):
    names = sorted(set(families))
    random.Random(seed).shuffle(names)
    heldout = set(names[:max(1, len(names) // 10)])
    train = torch.tensor([i for i, family in enumerate(families) if family not in heldout])
    test = torch.tensor([i for i, family in enumerate(families) if family in heldout])
    return train, test


def batch_for(glyphs, rows, rng, device):
    ids = torch.rand(len(rows), len(CHARS), generator=rng).argsort(dim=1)[:, :REFERENCES + 1]
    images = glyphs[rows[:, None], ids].to(device).float().div_(255)
    refs = images[:, :REFERENCES].mul(2).sub(1)
    return refs, ids[:, :REFERENCES].to(device), ids[:, -1].to(device), images[:, -1:]


def make_templates(glyphs, train):
    copies = (glyphs[rows].sum(dim=0, dtype=torch.float32) for rows in train.split(96))
    return (sum(copies).unsqueeze(1) / (len(train) * 255)) * 2 - 1


def draw_sheet(rows, headers, path):
    label_width = 170
    cell = SIZE + 6
    sheet = Image.new("RGB", (label_width + cell * len(headers) + 10, 34 + cell * len(rows)), "#eeeeee")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=13)
    bold = ImageFont.load_default(size=16)
    for i, header in enumerate(headers):
        draw.text((label_width + cell * i + 5, 10), header, fill="#222222", font=font)
    for row, (label, images) in enumerate(rows):
        y = 31 + cell * row
        draw.text((9, y + 22), label[:24], fill="#222222", font=bold)
        for col, image in enumerate(images):
            arr = ((1 - image.detach().cpu().squeeze().clamp(0, 1)) * 255).byte().numpy()
            sheet.paste(Image.fromarray(arr), (label_width + cell * col, y))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def evaluate(model, data, test, kind, device, destination, steps):
    rng = torch.Generator().manual_seed(806)
    glyphs = data["glyphs"]
    model.eval()
    errors, overlaps = [], []
    sheet = []
    rows = test[torch.randint(len(test), (128,), generator=rng)]
    for batch in rows.split(32):
        refs, ref_ids, targets, expected = batch_for(glyphs, batch, rng, device)
        noise = torch.randn(expected.shape, generator=rng).to(device)
        prediction = sample(model, refs, ref_ids, targets, kind, noise, steps)
        errors.append((prediction - expected).abs().mean(dim=(1, 2, 3)).cpu())
        binary, truth = prediction > 0.5, expected > 0.5
        overlaps.append(((binary & truth).sum(dim=(1, 2, 3)) / (binary | truth).sum(dim=(1, 2, 3)).clamp_min(1)).cpu())
        if not sheet:
            for i, index in enumerate(batch[:10].tolist()):
                example = [(ref + 1) / 2 for ref in refs[i]]
                sheet.append((f'{data["families"][index]} · {CHARS[targets[i].item()]}', [*example, prediction[i], expected[i]]))
    draw_sheet(sheet, [*[str(i + 1) for i in range(REFERENCES)], "Generated", "Actual"], destination)
    return torch.cat(errors).mean().item(), torch.cat(overlaps).mean().item()


def save_checkpoint(path, model, optimizer, step, kind, rng):
    temporary = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                "kind": kind, "rng": rng.get_state()}, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--kind", choices=("flow", "direct"), default="flow")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--sample-steps", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.batch, args.sample_steps, args.save_every) < 1:
        parser.error("step counts and batch size need to be positive")

    device = select_device(args.device)
    torch.set_num_threads(6)
    args.run.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.run / "model.pt"
    if checkpoint_path.exists() != args.resume:
        parser.error("use --resume for an existing checkpoint, or set a fresh run directory")

    data = torch.load(args.data, map_location="cpu", weights_only=True)
    train, test = split_families(data["families"], 141)
    rng = torch.Generator().manual_seed(24)
    torch.manual_seed(24)
    model = GlyphModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    start_step = 0
    if args.resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["kind"] != args.kind:
            parser.error("--kind must match the checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        rng.set_state(checkpoint["rng"])
        start_step = checkpoint["step"]
    else:
        model.templates.copy_(make_templates(data["glyphs"], train).to(device))
    print(f"{device} · {args.kind} · {sum(p.numel() for p in model.parameters()):,} parameters"
          f" · {len(train):,} training faces · {len(test):,} held-out faces", flush=True)

    start = time.monotonic()
    recent = []
    model.train()
    for step in range(start_step + 1, args.steps + 1):
        rows = train[torch.randint(len(train), (args.batch,), generator=rng)]
        refs, ref_ids, targets, expected = batch_for(data["glyphs"], rows, rng, device)
        condition = model.condition(refs, ref_ids, targets)
        template = model.templates[targets]
        optimizer.zero_grad(set_to_none=True)
        if args.kind == "flow":
            t = torch.rand(args.batch, generator=rng).to(device)
            origin = template + 0.5 * torch.randn(expected.shape, generator=rng).to(device)
            clean = expected * 2 - 1
            mixed = torch.lerp(origin, clean, t[:, None, None, None])
            loss = F.mse_loss(model(mixed, t, condition, template), clean - origin)
        else:
            logits = model(torch.zeros_like(expected), expected.new_zeros(args.batch), condition, template)
            predicted = logits.sigmoid()
            dice = (2 * (predicted * expected).sum((1, 2, 3)) + 1) / (
                predicted.sum((1, 2, 3)) + expected.sum((1, 2, 3)) + 1)
            loss = F.binary_cross_entropy_with_logits(logits, expected) + 1 - dice.mean()
        loss.backward()
        optimizer.step()

        recent.append(loss.detach())
        if step == start_step + 1 or step % 100 == 0:
            average = torch.stack(recent).mean().item()
            if not torch.isfinite(torch.tensor(average)):
                raise RuntimeError(f"Nonfinite loss at step {step}")
            print(f"step {step:>5} / {args.steps} · loss {average:.4f} · "
                  f"{(step - start_step) / (time.monotonic() - start):.1f} steps/s", flush=True)
            recent.clear()
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(checkpoint_path, model, optimizer, step, args.kind, rng)

    mae, iou = evaluate(model, data, test, args.kind, device, args.run / "heldout.png", args.sample_steps)
    print(f"Held-out · 128 glyphs · MAE {mae:.3f} · foreground IoU {iou:.3f}", flush=True)


if __name__ == "__main__":
    main()
