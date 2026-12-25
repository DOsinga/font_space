"""Learn a font encoder with either the frozen Font Space decoder or a fresh decoder."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from compare_original import CACHE, load
from embed import load_font_data
from encoder import FontEncoder, character_loss, contrastive_loss, training_mask
from paired import GlyphDecoder
from prepare import CHARS
from train import select_device
from train_original import save
from train_spatial import decoder as spatial_decoder


def batches(mask, batch, seed, rounds):
    rng = torch.Generator().manual_seed(seed)
    n = mask.sum(1, keepdim=True)
    if n.min() < 24:
        raise ValueError("A pair of eight-letter views and eight targets need 24 distinct glyphs")
    for step in range(rounds):
        if step % 8 == 0:
            order = torch.rand(mask.shape, generator=rng).masked_fill_(~mask, 2).argsort(1)
        # Over eight rounds every training character is a target at least once.
        index = (torch.arange(24) + (step % 8) * 8) % n
        ids = order.gather(1, index)
        for rows in torch.randperm(len(mask), generator=rng).split(batch):
            yield step, rows, ids.index_select(0, rows)


def train(glyphs, mask, decoder, args, name, rounds, lr, strength, initial=None):
    torch.manual_seed(args.seed)
    device = next(decoder.parameters()).device
    joint = args.joint or args.refine_joint is not None
    encoder = FontEncoder().to(device)
    if initial is not None:
        encoder.load_state_dict(initial)
    classifier = nn.Sequential(nn.Linear(40, 128), nn.GELU(), nn.Linear(128, 62)).to(device)
    parameters = list(encoder.parameters())
    if joint:
        parameters.extend(decoder.parameters())
    optimizer = torch.optim.AdamW([{"params": parameters}, {"params": classifier.parameters(), "lr": .002}], lr=lr)
    alphabet = torch.eye(62, device=device)
    steps_per_round = math.ceil(len(mask) / args.batch)
    steps = steps_per_round * rounds
    seed = args.seed if initial is None else args.seed + 1
    run = args.out / name
    run.mkdir(parents=True, exist_ok=True)
    done, elapsed = 0, 0
    if (run / "latest.pt").exists():
        if not args.resume:
            raise FileExistsError(f"Use --resume for {run}")
        state = load(run / "latest.pt")
        assert (rounds, args.batch, seed, strength) == (state["rounds"], state["batch"], state["seed"], state["strength"])
        encoder.load_state_dict(state["encoder"])
        if joint:
            decoder.load_state_dict(state["joint_decoder"])
        classifier.load_state_dict(state["classifier"])
        optimizer.load_state_dict(state["optimizer"])
        done, elapsed = state["step"], state["seconds"]
        if done == steps:
            return encoder.state_dict()

    start = time.monotonic()
    totals = torch.zeros(4, device=device)
    count = 0
    for step, (r, rows, ids) in enumerate(batches(mask, args.batch, seed, rounds), 1):
        if step <= done:
            continue
        progress = (step - 1) / steps
        warmup = min(1., step / min(150, steps * .08))
        optimizer.param_groups[0]["lr"] = lr * warmup * (.55 + .45 * math.cos(math.pi * progress))
        index = (rows[:, None] * len(CHARS) + ids).flatten()
        images = glyphs.index_select(0, index).view(len(rows), 24, 64, 64).to(device).float().div_(255)
        ids = ids.to(device)
        refs = ids[:, 8:].reshape(-1, 8)
        styles = encoder(images[:, 8:].reshape(-1, 8, 64, 64), refs)
        x = torch.cat([styles.repeat_interleave(4, dim=0), alphabet[ids[:, :8].flatten()]], dim=1)
        target = images[:, :8].reshape(-1, 4096)
        logits = decoder(x)
        p = logits.sigmoid()
        dice = (2 * (p * target).sum(1) + 1) / (p.sum(1) + target.sum(1) + 1)
        reconstruction = F.binary_cross_entropy_with_logits(logits, target) + 1 - dice.mean()
        contrast = contrastive_loss(styles.reshape(len(rows), 2, 40))
        adversary = character_loss(classifier, styles, refs, strength)
        loss = reconstruction + .02 * contrast + adversary
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 1.)
        optimizer.step()
        totals += torch.stack([reconstruction, contrast, adversary, dice.mean()]).detach()
        count += 1
        end_round = step % steps_per_round == 0
        if step in (1, 20, 100) or step % 250 == 0 or end_round:
            values = (totals / count).tolist()
            if not all(map(math.isfinite, values)):
                raise ArithmeticError(values)
            seconds = elapsed + time.monotonic() - start
            record = dict(step=step, round=r+1, seconds=seconds, reconstruction=values[0],
                          contrast=values[1], classifier=values[2], dice=values[3])
            print(f"{name} {step}/{steps} · {seconds:.1f}s · recon {values[0]:.4f} · "
                  f"contrast {values[1]:.3f} · classifier {values[2]:.4f} · dice {values[3]:.4f}", flush=True)
            with (run / "history.jsonl").open("a") as out:
                out.write(json.dumps(record) + "\n")
            totals.zero_()
            count = 0
        if end_round:
            model = dict(encoder=encoder.state_dict(), step=step, seconds=seconds, seed=seed, rounds=rounds,
                         batch=args.batch, strength=strength, decoder=None if joint else str(args.decoder))
            if joint:
                model["joint_decoder"] = decoder.state_dict()
            save(run / "model.pt", model)
            save(run / "latest.pt", dict(**model, classifier=classifier.state_dict(), optimizer=optimizer.state_dict()))
    return encoder.state_dict()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=CACHE / "bernhardsson-fonts.hdf5")
    parser.add_argument("--decoder", type=Path, default=Path("runs/paired-film/pairs/model.pt"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=88)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--extra", type=int, default=3)
    parser.add_argument("--strength", type=float, default=.15)
    parser.add_argument("--seed", type=int, default=83)
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--joint", action="store_true", help="Train the encoder and decoder together from scratch")
    mode.add_argument("--refine-joint", type=Path, help="Compare matched continuations of a joint model")
    args = parser.parse_args()
    torch.set_num_threads(5)
    device = select_device(args.device)
    torch.manual_seed(args.seed)
    print(f"{device} · loading {args.data}", flush=True)
    glyphs = load_font_data(args.data)["glyphs"]
    mask = training_mask(len(glyphs))
    print(f"{len(mask):,} faces · {mask.sum():,} training glyphs · {(~mask).sum():,} withheld", flush=True)
    glyphs = glyphs.view(-1, 64, 64)
    if args.refine_joint:
        state = load(args.refine_joint)
        for name, strength in [("control", 0.), ("adversarial", args.strength)]:
            decoder = spatial_decoder().to(device)
            decoder.load_state_dict(state["joint_decoder"])
            train(glyphs, mask, decoder, args, name, args.extra, .00025, strength, state["encoder"])
        return
    if args.joint:
        train(glyphs, mask, spatial_decoder().to(device), args, "joint", args.rounds, .0015, 0.)
        return
    decoder = GlyphDecoder(load(args.decoder)).to(device).eval().requires_grad_(False)
    initial = train(glyphs, mask, decoder, args, "base", args.rounds, .001, 0.)
    if args.extra:
        train(glyphs, mask, decoder, args, "direct", args.extra, .00035, 0., initial)
        train(glyphs, mask, decoder, args, "adv", args.extra, .00035, args.strength, initial)


if __name__ == "__main__":
    main()
