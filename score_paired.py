"""Compare the original spatial model and four fine-tunes on three fixed evaluation sets."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from compare_original import CACHE, dilate, load, models, sheet
from embed import load_font_data
from paired import GlyphDecoder, PAIRS, split_data
from prepare import CHARS
from train import select_device


LABELS = {"baseline": "Spatial, 12 epochs", "control": "Extra training", "pairs": "Paired loss",
          "film": "FiLM", "both": "Both"}


def fit_styles(net, center, refs, letters, steps=120):
    n, count = refs.shape[:2]
    style = torch.nn.Parameter(center[None].expand(n, -1).clone())
    optimizer = torch.optim.Adam([style], lr=.045)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.001)
    target = refs.flatten(0, 1).flatten(1).float() / 255
    for _ in range(steps):
        x = torch.cat([style.repeat_interleave(count, dim=0), letters], dim=1)
        z = net(x)
        p = z.sigmoid()
        dice = (2 * (p * target).sum(1) + 1) / (p.sum(1) + target.sum(1) + 1)
        loss = F.binary_cross_entropy_with_logits(z, target) + 1 - dice.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    return style.detach().cpu()


def tail_counts(predicted, actual, o):
    row = np.arange(64)[None, :, None]
    bottom = (o * row).max((1, 2), keepdims=True)
    region = ~dilate(dilate(o)) & (row >= bottom - 8)
    y, t = predicted & region, actual & region
    return np.stack([(y & t).sum((1,2)), y.sum((1,2)), t.sum((1,2)), o.sum((1,2))], 1)


def tail_summary(counts):
    hit, drawn, actual, bowl = counts.T
    valid = (actual >= 8) & (bowl >= 25)
    negative = (actual < 8) & (bowl >= 25)
    hits = hit[valid].sum()
    return dict(count=int(valid.sum()), iou=hits / max(1, (drawn+actual-hit)[valid].sum()),
                recall=hits / max(1, actual[valid].sum()), precision=hits / max(1, drawn[valid].sum()),
                misses=int((hit[valid] == 0).sum()), false_tails=int((drawn[negative] >= 8).sum()),
                negatives=int(negative.sum()))


@torch.inference_mode()
def measure(net, styles, data, face, char, device):
    alphabet = torch.eye(62)
    metrics, tails, q_images = [], [], []
    for i, j in zip(face.split(512), char.split(512)):
        x = torch.cat([styles[i], alphabet[j]], 1).to(device)
        p = net(x).sigmoid().cpu().numpy().reshape(-1, 64, 64)
        t = data[i, j].numpy().astype(np.float32) / 255
        y, g = p > .5, t > .5
        pred_edge, real_edge = y & dilate(~y), g & dilate(~g)
        hits = (pred_edge & dilate(real_edge)).sum((1, 2)) + (real_edge & dilate(pred_edge)).sum((1, 2))
        edges = pred_edge.sum((1, 2)) + real_edge.sum((1, 2))
        metrics.append(np.stack([(y & g).sum((1, 2)) / (y | g).sum((1, 2)).clip(min=1),
                                 np.abs(p - t).mean((1, 2)), hits, edges,
                                 ((p >= .1) & (p <= .9)).sum((1, 2)), (p >= .1).sum((1, 2))], 1))
        q = j == CHARS.index("Q")
        if q.any():
            o = data[i[q], CHARS.index("O")].numpy() > 127
            tails.append(tail_counts(y[q.numpy()], g[q.numpy()], o))
            q_images.append((255 * p[q.numpy()]).round().astype(np.uint8))
    return np.concatenate(metrics), np.concatenate(tails), np.concatenate(q_images)


def summary(metrics, tails, char):
    iou, mae, hits, edges, gray, visible = metrics.T
    letters = {b: iou[char == CHARS.index(b)].mean() for a, b in PAIRS}
    others = ~np.isin(char, [CHARS.index(c) for c in "".join(PAIRS)])
    return dict(n=len(iou), iou=iou.mean(), mae=mae.mean(), contour=hits.sum()/edges.sum(),
                midtones=gray.sum()/visible.sum(), letters=letters, other_iou=iou[others].mean(),
                q=tail_summary(tails))


def compare(results, face):
    stats = {}
    for name in ("pairs", "film", "both"):
        diff = results[name][:, 0] - results["control"][:, 0]
        clustered = np.bincount(face, weights=diff-diff.mean())
        stats[name] = dict(difference=diff.mean(), ci95_half_width=1.96*np.linalg.norm(clustered)/len(diff))
    return stats


def tail_changes(control, experiment):
    _, _, actual, bowl = control.T
    valid = (actual >= 8) & (bowl >= 25)
    a, b = control[valid].T, experiment[valid].T
    assert np.array_equal(a[2:], b[2:])

    def ratio(counts):
        hits, drawn, actual, _ = counts
        union = drawn + actual - hits
        iou = hits.sum() / union.sum()
        return iou, (hits - iou * union) / union.sum()

    before, u = ratio(a)
    after, v = ratio(b)
    return dict(difference=after - before, ci95_half_width=1.96 * np.linalg.norm(v - u),
                recovered=int(((a[0] == 0) & (b[0] > 0)).sum()),
                lost=int(((a[0] > 0) & (b[0] == 0)).sum()))


def draw(path, rows, title, mask):
    picks = np.random.default_rng(116).choice(np.flatnonzero(mask), min(12, int(mask.sum())), replace=False)
    images = []
    for label, tiles in rows.items():
        images.append((label, np.hstack([np.pad(t, ((0, 0), (0, 10))) for t in tiles[picks]])))
    sheet(images, title).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("benchmarks", type=Path)
    parser.add_argument("--source", type=Path, default=Path("runs/spatial-matched/model.pt"))
    parser.add_argument("--data", type=Path, default=CACHE / "bernhardsson-fonts.hdf5")
    parser.add_argument("--original", type=Path, help="Include Bernhardsson's published checkpoint")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(5)
    device = select_device(args.device)
    output = args.benchmarks / "results"
    output.mkdir(exist_ok=True, parents=True)
    data = load_font_data(args.data)["glyphs"]
    test = split_data(len(data))[2].sort().values
    face, char = test // 62, test % 62
    unique = np.load(args.benchmarks / "unique/unique.npy")
    keep = unique[face.numpy()]
    q = char == CHARS.index("Q")
    q_face = face[q]
    queries = load(args.benchmarks / "unseen/unseen.pt")
    assert queries["chars"] == CHARS
    refs = torch.tensor([CHARS.index(c) for c in queries["refs"]])
    unknown = torch.tensor([j for j, c in enumerate(CHARS) if c not in queries["refs"]])
    external = queries["glyphs"]
    assert len(set(queries["families"])) == len(external)
    assert (queries["scores"] < queries["cutoff"]).all()
    ref_images = external[:, refs].to(device)
    ref_letters = torch.eye(62)[refs].repeat(len(external), 1).to(device)
    uface = torch.arange(len(external)).repeat_interleave(len(unknown))
    uchar = unknown.repeat(len(external))
    print(device, "full", len(test), "filtered", int(keep.sum()), "external", len(uface), flush=True)
    known_stats, unseen_stats = {}, {}
    samples = {"Actual Q": data[q_face, CHARS.index("Q")].numpy()}
    outside = {"Actual Q": external[:, CHARS.index("Q")].numpy()}
    report = {}
    arrays = dict(face=face.numpy(), char=char.numpy(), keep=keep, external_face=uface.numpy(),
                  external_char=uchar.numpy())
    labels = {"published": "Bernhardsson", **LABELS} if args.original else LABELS
    for name, label in labels.items():
        if name == "published":
            with torch.no_grad():
                net, styles = next(models(args, None))
        else:
            ck = load(args.source if name == "baseline" else args.run / name / "model.pt")
            if name != "baseline":
                assert ck["epoch"] == ck["epochs"] and ck["variant"] == name
            net = GlyphDecoder(ck)
            styles = ck["styles"]
        net.eval().requires_grad_(False).to(device)
        metrics, tails, samples[label] = measure(net, styles, data, face, char, device)
        if name != "published":
            assert abs(metrics[:, 0].mean() - ck["iou"]) < 1e-5
        center = styles.mean(0).to(device)
        fitted = fit_styles(net, center, ref_images, ref_letters)
        other, otails, outside[label] = measure(net, fitted, external, uface, uchar, device)
        known_stats[name], unseen_stats[name] = metrics, other
        report[name] = {"full": summary(metrics, tails, char.numpy()),
                        "unique": summary(metrics[keep], tails[unique[q_face.numpy()]], char.numpy()[keep]),
                        "unseen": summary(other, otails, uchar.numpy())}
        arrays[name] = metrics
        arrays[name + "_tails"] = tails
        arrays[name + "_external"] = other
        arrays[name + "_external_tails"] = otails
        arrays[name + "_fitted"] = fitted.numpy()
        print(name, json.dumps(report[name]), flush=True)
    report["paired_changes"] = {
        "full": compare(known_stats, face.numpy()),
        "unique": compare({k: v[keep] for k, v in known_stats.items()}, face.numpy()[keep]),
        "unseen": compare(unseen_stats, uface.numpy())}
    for name in ("pairs", "film", "both"):
        for key, mask in (("full", slice(None)), ("unique", unique[q_face.numpy()])):
            report["paired_changes"][key][name]["tail"] = tail_changes(
                arrays["control_tails"][mask], arrays[name + "_tails"][mask])
    print(json.dumps(report["paired_changes"]), flush=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(output / "per_glyph.npz", **arrays)
    eligible = (tails[:, 2] >= 8) & (tails[:, 3] >= 25)
    draw(output / "q.png", samples, "Held-out Qs from fonts without a close match", unique[q_face.numpy()] & eligible)
    draw(output / "unseen.png", outside, "New fonts inferred from 12 other characters", np.ones(len(external), bool))


if __name__ == "__main__":
    main()
