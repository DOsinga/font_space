"""Compare expanded paired checkpoints to the original 40-dimensional paired model."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compare_original import CACHE, load, sheet
from embed import load_font_data
from export_distance import EXAMPLES
from paired import GlyphDecoder, split_data
from prepare import CHARS
from score_distance import change, render
from score_paired import fit_styles, measure, summary, tail_changes


@torch.inference_mode()
def overlap(net, styles, data, face, char):
    scores = []
    letters = torch.eye(62)
    for i, j in zip(face.split(512), char.split(512)):
        x = torch.cat([styles[i], letters[j]], 1)
        y = net(x).reshape(-1, 64, 64) > 0
        t = data[i, j] > 127
        scores.append((y & t).sum((1, 2)) / (y | t).sum((1, 2)).clamp_min(1))
    return torch.cat(scores).double().mean().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--previous", type=Path, default=Path("runs/paired-film"))
    parser.add_argument("--data", type=Path, default=CACHE / "bernhardsson-fonts.hdf5")
    parser.add_argument("--dimensions", nargs="+", type=int, default=[128, 256])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(5)
    bench = args.previous / "benchmarks"
    out = args.run / "results"
    out.mkdir(parents=True, exist_ok=True)
    data = load_font_data(args.data)["glyphs"]
    previous = np.load(bench / "results/per_glyph.npz")
    face, char, ext_face, ext_char = [torch.from_numpy(previous[k])
                                     for k in ("face", "char", "external_face", "external_char")]
    assert torch.equal(face * 62 + char, split_data(len(data))[2].sort().values)
    keep = previous["keep"]
    qkeep = keep[char.numpy() == CHARS.index("Q")]
    ext = load(bench / "unseen/unseen.pt")
    refs = torch.tensor([CHARS.index(c) for c in ext["refs"]])
    assert not torch.isin(ext_char, refs).any()
    ref_images = ext["glyphs"][:, refs]
    ref_letters = torch.eye(62)[refs].repeat(len(ref_images), 1)
    ref_face = torch.arange(len(ref_images)).repeat_interleave(len(refs))
    ref_char = refs.repeat(len(ref_images))

    rng = np.random.default_rng(116)
    train = np.ones(data.shape[:2], dtype=bool)
    train[face.numpy(), char.numpy()] = False
    train_char = torch.from_numpy((train * rng.random(train.shape)).argmax(1))
    train_face = torch.arange(len(data))
    probe = rng.choice(len(face), 32768, replace=False)
    sample_face = torch.tensor([f for f, _ in EXAMPLES])
    sample_char = torch.tensor([CHARS.index(c) for _, c in EXAMPLES])
    assert not train[sample_face.numpy(), sample_char.numpy()].any()
    rows = [("Target", data[sample_face, sample_char].numpy())]
    baseline, tails40, external40 = (previous[k] for k in ("pairs", "pairs_tails", "pairs_external"))
    report = {}
    for width in [40, *args.dimensions]:
        folder = args.previous if width == 40 else args.run / str(width)
        ck = load(folder / "pairs/model.pt")
        assert ck["epoch"] == ck["epochs"] == 3 and ck["variant"] == "pairs"
        styles = ck["styles"]
        assert styles.shape == (len(data), width)
        net = GlyphDecoder(ck).eval().requires_grad_(False)
        if width == 40:
            known, tails = baseline, tails40
        else:
            known, tails, _ = measure(net.to(args.device), styles, data, face, char, args.device)
            net.cpu()
        assert abs(known[:, 0].mean() - ck["iou"]) < 1.e-5
        fitted = fit_styles(net, styles.mean(0), ref_images, ref_letters)
        external, etails, _ = measure(net, fitted, ext["glyphs"], ext_face, ext_char, "cpu")
        if width == 40:
            np.testing.assert_allclose(external[:, 0], external40[:, 0], atol=1.e-6)
        result = dict(full=summary(known, tails, char.numpy()),
                      unique=summary(known[keep], tails[qkeep], char.numpy()[keep]),
                      unseen=summary(external, etails, ext_char.numpy()),
                      reference_iou=overlap(net, fitted, ext["glyphs"], ref_face, ref_char),
                      training_sample_iou=overlap(net, styles, data, train_face, train_char),
                      decoder_parameters=sum(p.numel() for p in net.parameters()),
                      embedding_parameters=styles.numel(), seconds=ck["elapsed"])
        if width > 40:
            zeroed = styles.clone()
            zeroed[:, 40:] = 0
            result["probe"] = dict(n=len(probe), iou=known[probe, 0].mean(),
                                   zeroed_iou=overlap(net, zeroed, data, face[probe], char[probe]),
                                   extra_std=styles[:, 40:].std().item())
            result["vs_40"] = dict(full=change(known, baseline, face.numpy()),
                                   unique=change(known[keep], baseline[keep], face.numpy()[keep]),
                                   unseen=change(external, external40, ext_face.numpy()),
                                   q=tail_changes(tails40, tails))
        x = torch.cat([styles[sample_face], torch.eye(62)[sample_char]], 1)
        pixels = render(net(x).reshape(-1, 64, 64), 64)
        rows.append((f"{width} dimensions", (pixels * 255).round().byte().numpy()))
        report[width] = result
        print(width, {k: round(result[k]["iou"], 6) for k in ("full", "unique", "unseen")},
              result["full"]["q"], result.get("probe"), flush=True)
        np.savez_compressed(out / f"{width}.npz", known=known, tails=tails, external=external,
                            fitted=fitted.numpy())
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    strips = [(name, np.hstack([np.pad(t, ((0, 0), (0, 10))) for t in tiles])) for name, tiles in rows]
    sheet(strips, "The same held-out letters at three embedding sizes").save(out / "letters.png")


if __name__ == "__main__":
    main()
