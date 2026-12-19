import argparse
import io
import random
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from fontTools.ttLib import TTFont, TTLibError
from PIL import Image, ImageDraw, ImageFont

CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
SIZE = 64
SUPERSAMPLE = 4


def render_font(raw, weight=None):
    canvas = SIZE * SUPERSAMPLE
    with TTFont(io.BytesIO(raw), lazy=True) as source:
        cmap = source.getBestCmap() or {}
        if any(cmap.get(ord(char), ".notdef") == ".notdef" for char in CHARS):
            return None

        axes = [axis.defaultValue for axis in source["fvar"].axes] if "fvar" in source else []
        if weight is not None:
            if not axes:
                return None
            axis = next((i for i, axis in enumerate(source["fvar"].axes) if axis.axisTag == "wght"), None)
            if axis is None:
                return None
            limits = source["fvar"].axes[axis]
            if not limits.minValue <= weight <= limits.maxValue or weight == axes[axis]:
                return None
            axes[axis] = weight

    def at_size(size):
        font = ImageFont.truetype(io.BytesIO(raw), size)
        if weight is not None:
            font.set_variation_by_axes(axes)
        return font

    font = at_size(canvas)
    boxes = [font.getbbox(char, anchor="ls") for char in CHARS]
    width = max(r - l for l, _, r, _ in boxes)
    height = max(b for _, _, _, b in boxes) - min(t for _, t, _, _ in boxes)
    font = at_size(max(1, int(canvas * min(1, (canvas - 32) / max(1, width, height)))))
    boxes = [font.getbbox(char, anchor="ls") for char in CHARS]
    top = min(t for _, t, _, _ in boxes)
    bottom = max(b for _, _, _, b in boxes)
    baseline = (canvas - top - bottom) // 2
    glyphs = []
    for char, (left, _, right, _) in zip(CHARS, boxes):
        frame = Image.new("L", (canvas, canvas))
        ImageDraw.Draw(frame).text(((canvas - left - right) // 2, baseline), char, fill=255, font=font, anchor="ls")
        glyphs.append(np.asarray(frame.resize((SIZE, SIZE), Image.Resampling.LANCZOS)))
    images = np.stack(glyphs)
    if images.max(axis=(1, 2)).min() < 64 or len({image.tobytes() for image in images}) < 40:
        return None
    return images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--families", type=int, default=0, help="0 uses every eligible family")
    parser.add_argument("--seed", type=int, default=39)
    args = parser.parse_args()
    if args.families < 0:
        parser.error("--families must be zero or a positive number")
    families = {}
    with ZipFile(args.archive) as archive:
        for member in archive.infolist():
            path = Path(member.filename)
            if (len(path.parts) == 4 and path.parts[1] == "ofl"
                    and path.suffix == ".ttf" and member.file_size < 2_000_000):
                families.setdefault(path.parts[2], []).append(member.filename)
        names = sorted(families)
        random.Random(args.seed).shuffle(names)
        data, groups, faces = [], [], []
        for family in names[:args.families or None]:
            for path in sorted(families[family]):
                raw = archive.read(path)
                for weight in (None, 300, 700) if "[" in path else (None,):
                    try:
                        glyphs = render_font(raw, weight)
                    except (OSError, TTLibError):
                        continue
                    if glyphs is not None:
                        data.append(glyphs)
                        groups.append(family)
                        faces.append(Path(path).stem + (f"@{weight}" if weight else ""))
    if len(set(groups)) < 2:
        raise ValueError("Need at least two eligible font families")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"glyphs": torch.from_numpy(np.stack(data)), "families": groups, "faces": faces}, args.output)
    print(f"Rendered {len(data)} faces across {len(set(groups))} families to {args.output}")


if __name__ == "__main__":
    main()
