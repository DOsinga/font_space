"""Rasterize the screened Google fonts at 256 px on the original 64 px test grid."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, __version__ as pillow_version, features


def draw(raw, chars, factor):
    font = ImageFont.truetype(io.BytesIO(raw), 256)
    boxes = []
    for char in chars:
        mask, (x, y) = font.getmask2(char, mode="L", anchor="ls")
        left, top, right, bottom = mask.getbbox()
        boxes.append((x + left, y + top, right - left, y + bottom))
    top = min(box[1] for box in boxes)
    height = max(box[3] for box in boxes) - top
    scale = 64 / max(height, max(box[2] for box in boxes))
    large = ImageFont.truetype(io.BytesIO(raw), 256 * factor)
    tiles = []
    for char, (left, _, width, _) in zip(chars, boxes):
        # The 64 px dataset rounds the draw size and the offset independently.
        w, h = width * scale, height * scale
        size = (factor * max(1, int(w)), factor * max(1, int(h)))
        offset = (factor * int((64 - w) / 2), factor * int((64 - h) / 2))
        crop = Image.new("L", (factor * width, factor * height))
        origin = (-factor * left, -factor * top)
        ImageDraw.Draw(crop).text(origin, char, 255, font=large, anchor="ls")
        tile = Image.new("L", (64 * factor, 64 * factor))
        tile.paste(crop.resize(size, Image.Resampling.LANCZOS), offset)
        tiles.append(np.asarray(tile))
    return np.stack(tiles)


def alignment(low, high):
    shrunk = high.reshape(len(low), 64, 4, 64, 4).mean(axis=(2, 4))
    a, b = low > 127.5, shrunk > 127.5
    iou = (a & b).sum((1, 2)) / (a | b).sum((1, 2)).clip(min=1)
    mae = np.abs(low - shrunk).mean((1, 2)) / 255

    def centroid(x):
        axes = np.stack([x.sum(1), x.sum(2)], axis=1)
        return (axes @ np.arange(64.)) / axes.sum(2).clip(min=1)

    shift = np.linalg.norm(centroid(low) - centroid(shrunk), axis=1)
    return np.stack([iou, mae, shift], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("unseen", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = torch.load(args.unseen, weights_only=True, map_location="cpu")
    chars = data["chars"]
    low = data["glyphs"].numpy()
    assert low.shape == (len(data["families"]), len(chars), 64, 64)
    dest = args.output / "highres.npy"
    high = np.lib.format.open_memmap(dest, mode="w+", dtype=np.uint8, shape=(*low.shape[:2], 256, 256))
    reports = []
    with ZipFile(args.archive) as source:
        paths = {(p.parts[2], p.stem): str(p) for p in map(Path, source.namelist())
                 if len(p.parts) == 4 and p.parts[1] == "ofl" and p.suffix == ".ttf"}
        for i, face in enumerate(zip(data["families"], data["faces"])):
            raw = source.read(paths[face])
            if not np.array_equal(draw(raw, chars, 1), low[i]):
                raise ValueError(f"{face} does not reproduce the stored glyphs on this renderer")
            high[i] = draw(raw, chars, 4)
            reports.append(alignment(low[i], high[i]))
            if i % 10 == 0:
                print(i + 1, face, reports[-1].mean(0), flush=True)
    high.flush()
    scores = np.stack(reports)
    targets = [i for i, c in enumerate(chars) if c not in data["refs"]]
    report = dict(chars=chars, refs=data["refs"], families=data["families"], faces=data["faces"],
                  shape=list(high.shape), pillow=pillow_version, freetype=features.version("freetype2"),
                  exact_64_glyphs=int(np.prod(low.shape[:2])), source_ppem=1024)
    for trial, values in (("all", scores), ("targets", scores[:, targets])):
        result = dict(count=int(np.prod(values.shape[:2])))
        for name, grid in zip(("iou", "mae", "centroid_shift_px64"), values.transpose(2, 0, 1)):
            result[name] = dict(mean=float(grid.mean()), p01=float(np.quantile(grid, .01)),
                                median=float(np.median(grid)), p99=float(np.quantile(grid, .99)),
                                min=float(grid.min()), max=float(grid.max()))
        report[trial] = result
        print(trial, json.dumps(result))
    (args.output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
