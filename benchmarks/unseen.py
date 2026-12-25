"""Screen Google Fonts against the training corpus using reference shapes only."""
import argparse
import io
import json
import string
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
import torch
from PIL import Image, ImageFont
from torch.nn import functional as F


CHARS = string.ascii_uppercase + string.ascii_lowercase + string.digits
REFS = "AHOPFTagnos2"
IDS = [CHARS.index(c) for c in REFS]
# These design series span several Google Fonts directory names.
SERIES = ("eduauvicwant", "jersey", "playwrite", "rubik", "tilt")
CACHE = Path.home() / "Library/Caches/font-completion"


def render(raw, *, variations=None):
    font = ImageFont.truetype(io.BytesIO(raw), 256)
    if variations is not None:
        font.set_variation_by_axes(variations)
    tiles, top, bottom, width = [], 0, 0, 0
    for char in CHARS:
        mask, (_, y) = font.getmask2(char, mode="L")
        tile = Image.frombytes("L", mask.size, bytes(mask))
        box = tile.getbbox()
        y += box[1]
        tile = tile.crop(box)
        top = min(top, y) if tiles else y
        bottom = max(bottom, y + tile.height)
        width = max(width, tile.width)
        tiles.append((tile, y))
    # Match the crop and centering in erikbern/deep-fonts/create_dataset.py.
    scale = 64 / max(width, bottom - top)
    height = (bottom - top) * scale
    glyphs = []
    for tile, y in tiles:
        w = tile.width * scale
        crop = Image.new("L", (tile.width, bottom - top))
        crop.paste(tile, (0, y - top))
        image = Image.new("L", (64, 64))
        small = crop.resize((max(1, int(w)), max(1, int(height))), Image.Resampling.LANCZOS)
        image.paste(small, (int((64 - w) / 2), int((64 - height) / 2)))
        glyphs.append(np.asarray(image))
    return torch.from_numpy(np.stack(glyphs))


def representatives(data):
    members = defaultdict(list)
    for i, (family, face) in enumerate(zip(data["families"], data["faces"])):
        members[family].append(i)

    def preference(i):
        face = data["faces"][i].lower()
        return ("@" in face, "italic" in face or "oblique" in face,
                "-regular" not in face, face)

    families = sorted(members)
    reps = [min(members[f], key=preference) for f in families]
    return families, members, reps


def rerender(data, reps, archive):
    with ZipFile(archive) as source:
        paths = {(p.parts[2], p.stem): str(p) for p in map(Path, source.namelist())
                 if len(p.parts) == 4 and p.parts[1] == "ofl" and p.suffix == ".ttf"}
        return torch.stack([render(source.read(paths[data["families"][i], data["faces"][i]])) for i in reps])


def descriptor(refs):
    x = refs.reshape(-1, 64, 64)
    ink = x >= 64
    present = ink.any((1, 2))

    def grid(mask):
        mask = mask.float()
        left = mask.argmax(1)
        right = 64 - mask.flip(1).argmax(1)
        pos = (torch.arange(48) + .5) / 48
        return (left[:, None] + (right-left)[:, None] * pos) / 32 - 1

    gx, gy = grid(ink.any(1)), grid(ink.any(2))
    coords = torch.stack(torch.broadcast_tensors(gx[:, None, :], gy[:, :, None]), 3)
    crops = F.grid_sample(x[:, None].float(), coords, align_corners=False)
    features = F.avg_pool2d(crops, 3).flatten(1)
    features[~present] = 0
    return F.normalize(features).view(len(refs), -1)


def signatures(glyphs):
    return torch.cat([descriptor(batch[:, IDS]) for batch in glyphs.split(128)])


def match(path, queries):
    highest = torch.full((len(queries),), -1.)
    nearest = torch.full((len(queries),), -1)
    with h5py.File(path, "r") as source:
        fonts = source["fonts"]
        for offset in range(0, len(fonts), 1024):
            training = signatures(torch.from_numpy(fonts[offset:offset+1024]))
            values, ids = (queries @ training.T).max(1)
            mask = values > highest
            highest[mask] = values[mask]
            nearest[mask] = ids[mask] + offset
        return highest / len(REFS), nearest, len(fonts)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--cutoff", type=float, default=.90)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    data = torch.load(args.cache/"glyphs.pt", map_location="cpu", weights_only=True)
    families, members, reps = representatives(data)
    aligned = rerender(data, reps, args.cache/"google-fonts.zip")
    print(f"Rendered {len(aligned)} representative faces", flush=True)
    pilot = signatures(data["glyphs"])
    fresh = signatures(aligned)
    cross = (pilot[reps] * fresh).sum(1) / len(REFS)
    print("Same-face cosine", cross.quantile(torch.tensor([0., .01, .05, .5, 1.])), flush=True)
    scores, ids, n_fonts = match(args.cache/"bernhardsson-fonts.hdf5", torch.cat([pilot, fresh]))
    best = [max(members[f] + [len(pilot) + i], key=lambda j: float(scores[j]))
            for i, f in enumerate(families)]
    family_scores = scores[best]
    blocked = {prefix for prefix in SERIES for i, f in enumerate(families)
               if f.startswith(prefix) and family_scores[i] >= args.cutoff}
    within = (fresh @ fresh.T) / len(REFS)
    picked, details = [], []
    for i, f in enumerate(families):
        if family_scores[i] >= args.cutoff:
            reason = "training_match"
        elif cross[i] < args.cutoff:
            reason = "unstable_render"
        elif f.startswith("yarndings"):
            reason = "symbols"
        elif f.startswith(tuple(blocked)):
            reason = "related_series"
        elif picked and within[i, picked].max() >= args.cutoff:
            reason = "test_match"
        else:
            reason = "kept"
            picked.append(i)
        j = best[i]
        details.append(dict(family=f, face=data["faces"][reps[i]], score=float(family_scores[i]),
                            rerender_similarity=float(cross[i]), decision=reason,
                            closest_view="pilot" if j < len(pilot) else "aligned",
                            closest_face=data["faces"][j if j < len(pilot) else reps[i]],
                            nearest_training_row=int(ids[j])))
    print("Family maxima", family_scores.quantile(torch.tensor([0., .1, .2, .5, .8, .9, 1.])))
    settings = dict(families=[families[i] for i in picked],
                    faces=[data["faces"][reps[i]] for i in picked],
                    chars=CHARS, refs=REFS, cutoff=args.cutoff,
                    scores=family_scores[picked], pilot_index=torch.tensor(reps)[picked])
    torch.save(dict(**settings, glyphs=aligned[picked]), args.output/"unseen.pt")
    torch.save(dict(**settings, glyphs=data["glyphs"][settings["pilot_index"]]), args.output/"pilot.pt")
    counts = Counter(d["decision"] for d in details)
    report = dict(refs=REFS, cutoff=args.cutoff, training_faces=n_fonts,
                  pilot_faces=len(pilot), families=len(families), counts=counts,
                  same_face_hits=int((cross >= args.cutoff).sum()),
                  excluded_series=sorted(blocked), family_details=details)
    (args.output/"audit.json").write_text(json.dumps(report, indent=2)+"\n")
    print(dict(counts))


if __name__ == "__main__":
    main()
