"""Evaluate learned geometry and rendering separately on the frozen font benchmarks."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from compare_original import CACHE, load
from embed import load_font_data
from paired import DISTANCE_VARIANTS, GlyphDecoder
from prepare import CHARS
from score_paired import fit_styles, measure, summary, tail_changes


def render(logits, size):
    field = F.interpolate(logits[:, None], size=size, mode="bilinear", align_corners=False)[:, 0]
    dy, dx = torch.gradient(field, dim=(1, 2))
    # Convert either model's local slope to a one-output-pixel antialiasing band.
    return (.5 + field / torch.hypot(dx, dy).clamp_min(1.e-6)).clamp(0, 1)


def metrics(image, target):
    y, t = image > .5, target > .5
    iou = (y & t).sum((1, 2)) / (y | t).sum((1, 2)).clamp_min(1)
    mae = (image - target).abs().mean((1, 2))
    gray = ((image >= .1) & (image <= .9)).sum((1, 2))
    visible = (image >= .1).sum((1, 2))
    return torch.stack([iou, mae, gray, visible], dim=1).double().numpy()


def stats(rows):
    iou, mae, gray, visible = rows.T
    return dict(iou=iou.mean(), mae=mae.mean(), midtones=gray.sum() / visible.sum())


@torch.inference_mode()
def enlarged(net, fitted, faces, chars, high):
    alphabet = torch.eye(62)
    soft, sharp, fields = [], [], []
    for i, j in zip(faces.split(96), chars.split(96)):
        x = torch.cat([fitted[i], alphabet[j]], 1)
        z = net(x).reshape(-1, 64, 64)
        truth = torch.from_numpy(high[i.numpy(), j.numpy()]).float() / 255
        blurry = F.interpolate(z[:, None].sigmoid(), size=256, mode="bilinear", align_corners=False)[:, 0]
        soft.append(metrics(blurry, truth))
        sharp.append(metrics(render(z, 256), truth))
        fields.append(z.numpy())
    return np.concatenate(soft), np.concatenate(sharp), np.concatenate(fields)


def change(a, b, groups):
    diff = a[:, 0] - b[:, 0]
    sums = np.bincount(groups, weights=diff - diff.mean())
    return dict(difference=diff.mean(), ci95_half_width=1.96 * np.linalg.norm(sums) / len(diff))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--previous", type=Path, default=Path("runs/paired-film"))
    parser.add_argument("--data", type=Path, default=CACHE / "bernhardsson-fonts.hdf5")
    parser.add_argument("--highres", type=Path, help="Output folder from benchmarks/highres.py")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--variants", nargs="+", choices=DISTANCE_VARIANTS, default=DISTANCE_VARIANTS)
    args = parser.parse_args()
    torch.set_num_threads(5)
    bench = args.previous / "benchmarks"
    out = args.run / "results"
    out.mkdir(parents=True, exist_ok=True)
    old = np.load(bench / "results/per_glyph.npz")
    test = load(bench / "unseen/unseen.pt")
    highres = args.highres or args.run / "highres"
    audit = json.loads((highres / "audit.json").read_text())
    for key in ("families", "faces", "chars", "refs"):
        assert audit[key] == test[key]
    high = np.load(highres / "highres.npy", mmap_mode="r")
    data = load_font_data(args.data)["glyphs"]
    face, char, ext_face, ext_char = [torch.from_numpy(old[k]) for k in ("face", "char", "external_face", "external_char")]
    keep = old["keep"]
    assert np.array_equal(keep, np.load(bench / "unique/unique.npy")[face.numpy()])
    qkeep = keep[char.numpy() == CHARS.index("Q")]
    refs = torch.tensor([CHARS.index(c) for c in test["refs"]])
    assert not torch.isin(ext_char, refs).any()
    assert len(ext_face) == len(test["families"]) * (62 - len(refs))
    reference = test["glyphs"][:, refs]
    letters = torch.eye(62)[refs].repeat(len(reference), 1)
    report, details = {}, {}
    for name in ("control", "pairs", *args.variants):
        trained = name in DISTANCE_VARIANTS
        ck = load((args.run if trained else args.previous) / name / "model.pt")
        assert ck["variant"] == name and ck["epoch"] == ck["epochs"] == 3
        net = GlyphDecoder(ck).eval().requires_grad_(False)
        if trained:
            known, tails, _ = measure(net.to(args.device), ck["styles"], data, face, char, args.device)
            fitted = fit_styles(net.cpu(), ck["styles"].mean(0), reference, letters)
        else:
            known, tails, fitted = old[name], old[name + "_tails"], torch.from_numpy(old[name + "_fitted"])
        assert abs(known[:, 0].mean() - ck["iou"]) < 1.e-5
        external, etails, _ = measure(net, fitted, test["glyphs"], ext_face, ext_char, "cpu")
        if not trained:
            np.testing.assert_allclose(external[:, 0], old[name + "_external"][:, 0], atol=1.e-6)
        soft, sharp, fields = enlarged(net, fitted, ext_face, ext_char, high)
        details[name] = known
        details[name + "_tails"] = tails
        details[name + "_external"] = external
        details[name + "_fitted"] = fitted.numpy()
        details[name + "_raw256"] = soft
        details[name + "_outline256"] = sharp
        details[name + "_fields"] = fields
        report[name] = dict(full=summary(known, tails, char.numpy()),
                            unique=summary(known[keep], tails[qkeep], char.numpy()[keep]),
                            unseen=summary(external, etails, ext_char.numpy()),
                            raw256=stats(soft), outline256=stats(sharp))
        if trained:
            base = "control" if name == "sdf" else "pairs"
            report[name]["vs_" + base] = dict(
                full=change(known, old[base], face.numpy()),
                unique=change(known[keep], old[base][keep], face.numpy()[keep]),
                tails=tail_changes(old[base + "_tails"], tails),
                unseen=change(external, old[base + "_external"], ext_face.numpy()),
                outline256=change(sharp, details[base + "_outline256"], ext_face.numpy()))
        print(name, {k:round(100*v["iou"], 3) for k,v in report[name].items() if "iou" in v},
              "Q", report[name]["full"]["q"], flush=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(out / "scores.npz", **details, face=face.numpy(), char=char.numpy(), keep=keep,
                        external_face=ext_face.numpy(), external_char=ext_char.numpy())


if __name__ == "__main__":
    main()
