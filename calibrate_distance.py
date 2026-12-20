"""Choose one contour level on 10% of test faces and evaluate it on the other 90%."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compare_original import CACHE, load
from embed import load_font_data
from paired import DISTANCE_VARIANTS, GlyphDecoder
from prepare import CHARS
from score_paired import tail_counts, tail_summary
from train import select_device


def overlap(y, t):
    return (y & t).sum(-1) / (y | t).sum(-1).clamp_min(1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--previous", type=Path, default=Path("runs/paired-film"))
    parser.add_argument("--data", type=Path, default=CACHE / "bernhardsson-fonts.hdf5")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--variants", nargs="+", default=("control", "pairs", *DISTANCE_VARIANTS))
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = select_device(args.device)
    glyphs = load_font_data(args.data)["glyphs"]
    previous = np.load(args.previous / "benchmarks/results/per_glyph.npz")
    face, char = torch.from_numpy(previous["face"]), torch.from_numpy(previous["char"])
    calibration = np.random.default_rng(116).random(len(glyphs)) < .1
    fit = torch.from_numpy(calibration[face.numpy()])
    check = ~fit
    levels = torch.arange(-16, 17, device=device, dtype=torch.float32) / 8
    for name in args.variants:
        folder = args.run if name in DISTANCE_VARIANTS else args.previous
        ck = load(folder / name / "model.pt")
        assert ck["epoch"] == ck["epochs"] == 3 and ck["variant"] == name
        net = GlyphDecoder(ck).eval().to(device)
        styles, alphabet = ck["styles"], torch.eye(62)
        for choosing, mask in ((True, fit), (False, check)):
            rows, tails, ink = [], [], []
            for i, j in zip(face[mask].split(512), char[mask].split(512)):
                x = torch.cat([styles[i], alphabet[j]], 1).to(device)
                z = net(x)
                t = glyphs[i, j].to(device).flatten(1) > 127
                if choosing:
                    rows.append(torch.stack([overlap(z > level, t) for level in levels]))
                else:
                    y = z > threshold
                    rows.append(torch.stack([overlap(z > 0, t), overlap(y, t)]))
                    ink.append(torch.stack([t.sum(), (z > 0).sum(), y.sum()]))
                    q = j == CHARS.index("Q")
                    if q.any():
                        o = glyphs[i[q], CHARS.index("O")].numpy() > 127
                        bits = torch.stack([z > 0, y, t])[:, q.to(device)].cpu().numpy().reshape(3, -1, 64, 64)
                        tails.append(np.stack([tail_counts(b, bits[2], o) for b in bits[:2]]))
            scores = torch.cat(rows, 1).cpu().double().mean(1)
            if choosing:
                threshold = float(levels[scores.argmax()].item())
                curve = scores.tolist()
        counts = torch.stack(ink).sum(0).cpu().tolist()
        report = dict(calibration_glyphs=int(fit.sum()), evaluation_glyphs=int(check.sum()),
                      calibration_faces=int(calibration.sum()), threshold=threshold, curve=curve,
                      original_iou=scores[0].item(), calibrated_iou=scores[1].item(),
                      original_ink=counts[1]/counts[0], calibrated_ink=counts[2]/counts[0],
                      tails=[tail_summary(t) for t in np.concatenate(tails, 1)])
        print(name, json.dumps({k:v for k,v in report.items() if k != "curve"}), flush=True)
        (args.run / "results" / f"level-{name}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
