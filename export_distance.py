"""Show held-out letters at several output sizes using the four frozen models."""
import argparse
import base64
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from compare_original import CACHE, load, sheet
from paired import GlyphDecoder
from prepare import CHARS
from score_distance import render


EXAMPLES = [(2746, "Q"), (8202, "Q"), (5115, "Q"), (46241, "Q"), (8343, "R"),
            (34158, "a"), (33202, "j"), (39177, "g"), (22921, "W")]
EXTERNAL = [("pacifico", "Q"), ("grapenuts", "y"), ("chokokutai", "R")]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--previous", type=Path, default=Path("runs/paired-film"))
    parser.add_argument("--data", type=Path, default=CACHE / "bernhardsson-fonts.hdf5")
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = args.run / "results"
    scores = np.load(out / "scores.npz")
    test = load(args.previous / "benchmarks/unseen/unseen.pt")
    high = np.load(args.run / "highres/highres.npy", mmap_mode="r")
    held = set((scores["face"] * 62 + scores["char"])[scores["keep"]])
    assert all(f * 62 + CHARS.index(c) in held for f, c in EXAMPLES)
    with h5py.File(args.data, "r") as source:
        actual = [source["fonts"][f, CHARS.index(c)] for f, c in EXAMPLES]
    titles = [f"{c} · Face {f}" for f, c in EXAMPLES]
    extra = []
    for family, char in EXTERNAL:
        i, j = test["families"].index(family), CHARS.index(char)
        rows = (scores["external_face"] == i) & (scores["external_char"] == j)
        extra.append(np.flatnonzero(rows).item())
        actual.append(high[i, j])
        titles.append(f"{char} · {test['faces'][i].split('-')[0]}")
    f, c = zip(*EXAMPLES)
    letters = torch.eye(62)[[CHARS.index(ch) for ch in c]]
    fields = []
    for run, name in [(args.previous, "control"), (args.run, "sdf"),
                      (args.previous, "pairs"), (args.run, "sdf-pairs")]:
        ck = load(run / name / "model.pt")
        x = torch.cat([ck["styles"][list(f)], letters], 1)
        z = GlyphDecoder(ck).eval()(x).view(-1, 64, 64).numpy()
        fields.append(np.concatenate([z, scores[name + "_fields"][extra]]))
    rows = []
    for label, pixels, z in zip(titles, actual, np.stack(fields, 1)):
        encoded = np.rint(z * 1024).clip(-32768, 32767).astype("<i2")
        rows.append(dict(label=label, source=base64.b64encode(pixels.tobytes()).decode(),
                         fields=base64.b64encode(encoded.tobytes()).decode()))
    template = Path(__file__).with_name("distance_view.html").read_text()
    html = template.replace("/* EXAMPLES */ null", json.dumps(rows, separators=(",", ":")).replace("<", "\\u003c"))
    if len(html.encode()) > 1_000_000:
        raise ValueError("Too many examples")
    (out / "font-edges.html").write_text(html)

    tiles = [("Reference", actual[:len(f)])]
    for label, field in zip(("Pixels", "Distance", "Paired", "Paired + distance"), fields):
        z = torch.from_numpy(field[:len(f)])
        if label == "Pixels":
            tiles.append(("Pixels, soft", (z.sigmoid() * 255).round().byte().numpy()))
        tiles.append((label, (render(z, 64) * 255).round().byte().numpy()))
    strips = [(name, np.hstack([np.pad(t, ((0, 0), (0, 10))) for t in line])) for name, line in tiles]
    sheet(strips, "Held-out letters from fonts without a close match").save(out / "sample.png")


if __name__ == "__main__":
    main()
