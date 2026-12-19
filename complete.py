import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from font_model import GlyphModel, REFERENCES, sample
from prepare import CHARS, SIZE, render_font
from train import draw_sheet, select_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--font", type=Path, help="sample references from a Latin TTF")
    source.add_argument("--reference", action="append", metavar="CHAR=PNG",
                        help="specify eight aligned dark-on-light reference images")
    parser.add_argument("--known", default="AHOgnops", help="eight characters to sample from --font")
    parser.add_argument("--targets", help="defaults to all remaining characters")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    if args.font:
        known = args.known
    else:
        pairs = [value.partition("=") for value in args.reference]
        if any(len(char) != 1 or not sep or not path for char, sep, path in pairs):
            parser.error("each --reference must be CHAR=PNG")
        known = "".join(char for char, _, _ in pairs)
    if len(known) != REFERENCES or len(set(known)) != REFERENCES or any(char not in CHARS for char in known):
        parser.error("provide eight distinct characters from A–Z, a–z and 0–9")
    targets = args.targets if args.targets is not None else "".join(char for char in CHARS if char not in known)
    if not targets or any(char not in CHARS or char in known for char in targets):
        parser.error("--targets must contain only characters absent from the eight references")

    indices = [CHARS.index(char) for char in known]
    if args.font:
        glyphs = render_font(args.font.read_bytes())
        if glyphs is None:
            parser.error("the source font needs usable A–Z, a–z and 0–9 glyphs")
        images = glyphs[indices]
    else:
        images = np.stack([
            np.asarray(ImageOps.invert(Image.open(path).convert("L")).resize((SIZE, SIZE), Image.Resampling.LANCZOS))
            for _, _, path in pairs
        ])

    device = select_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = GlyphModel().to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    refs = torch.tensor(images, device=device).float().div_(255)
    reference_ids = torch.tensor(indices, device=device)
    rng = torch.Generator().manual_seed(args.seed)
    generated = {}
    for offset in range(0, len(targets), 32):
        chars = targets[offset:offset + 32]
        count = len(chars)
        ids = torch.tensor([CHARS.index(char) for char in chars], device=device)
        noise = torch.randn(count, 1, SIZE, SIZE, generator=rng).to(device)
        predictions = sample(model, refs.mul(2).sub(1).expand(count, -1, -1, -1),
                             reference_ids.expand(count, -1), ids, checkpoint["kind"], noise, args.steps)
        generated.update(zip(chars, predictions.cpu()))

    rows = [("References", list(refs.cpu()))]
    for offset in range(0, len(targets), REFERENCES):
        chars = targets[offset:offset + REFERENCES]
        rows.append((" ".join(chars), [generated[char] for char in chars]))
    draw_sheet(rows, list(known), args.output)


if __name__ == "__main__":
    main()
