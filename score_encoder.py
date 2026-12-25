"""Compare eight-glyph font codes on unfamiliar families and withheld letters of known faces."""
import argparse
import json
from pathlib import Path
import time

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from compare_original import CACHE, dilate, load, models
from paired import GlyphDecoder, split_data
from prepare import CHARS
from score_paired import fit_styles
from train import select_device
from train_original import save
from train_spatial import decoder as spatial_decoder


REFS = "AHOagns2"
OTHER = "DEPilrt7"


def references(glyphs, chars):
    ids = torch.tensor([CHARS.index(c) for c in chars])
    return glyphs[:, ids], ids.expand(len(glyphs), -1)


def random_views(glyphs, targets, count):
    n = len(glyphs)
    rng = torch.Generator().manual_seed(436)
    for _ in range(count):
        order = torch.rand(n, len(CHARS), generator=rng).argsort(1)
        first, second = order[:, :8], order[:, 8:16]
        ids = torch.cat([first, second])
        images = glyphs[torch.arange(n).repeat(2)[:, None], ids]
        keep = torch.zeros_like(order, dtype=torch.bool)
        keep[:, targets] = True
        keep.scatter_(1, order[:, :16], False)
        yield (images, ids), torch.where(keep)


def familiar(path):
    rng = np.random.default_rng(116)
    with h5py.File(path) as source:
        fonts = source["fonts"]
        rows = np.sort(rng.choice(len(fonts), 1280, replace=False))
        glyphs = torch.from_numpy(fonts[rows])
        test = torch.zeros(len(fonts) * len(CHARS), dtype=torch.bool)
        test[split_data(len(fonts))[2]] = True
    mask = test.view(-1, len(CHARS))[rows]
    ids = torch.from_numpy(rng.random(mask.shape)).masked_fill_(mask, 2).argsort(1)[:, :8]
    faces = torch.arange(len(rows))[:, None]
    assert not mask[faces, ids].any()
    return rows, (glyphs[faces, ids], ids), torch.where(mask), glyphs[mask]


def retrieval(first, second):
    center = (first.mean(0) + second.mean(0)) / 2
    sim = F.normalize(first - center) @ F.normalize(second - center).T
    same = sim.diag()
    rank = (sim >= same[:, None]).sum(1)
    return dict(correct=int((rank == 1).sum()), n=len(rank), mean_rank=float(rank.float().mean()),
                same_cosine=float(same.mean()), other_cosine=float(sim[~torch.eye(len(rank), dtype=bool)].mean()))


@torch.inference_mode()
def encode(net, refs, device):
    glyphs, ids = refs
    return torch.cat([net(g.to(device).float() / 255, i.to(device)).cpu()
                      for g, i in zip(glyphs.split(128), ids.split(128))])


@torch.inference_mode()
def predict(net, styles, targets, device, flow, steps):
    faces, ids = targets
    alphabet = torch.eye(len(CHARS), device=device)
    rng = torch.Generator().manual_seed(806)
    results = []
    batch = 128 if flow else 512
    for face, chars in zip(faces.split(batch), ids.split(batch)):
        z, letters = styles[face].to(device), chars.to(device)
        pred = net(torch.cat([z, alphabet[letters]], 1)).sigmoid()
        if flow:
            from encoder_flow import sample_flow
            noise = torch.randn(pred.shape, generator=rng).to(device)
            pred = sample_flow(flow, pred, z, letters, noise, steps=steps)
        results.append(pred.reshape(-1, 64, 64).cpu())
    return torch.cat(results)


def scores(predictions, actual):
    p, t = predictions.numpy(), actual.numpy().astype("f") / 255
    y, g = p > .5, t > .5
    iou = (y & g).sum((1, 2)) / (y | g).sum((1, 2)).clip(min=1)
    mae = np.abs(p - t).mean((1, 2))
    edge, real = y & dilate(~y), g & dilate(~g)
    hits = (edge & dilate(real)).sum((1, 2)) + (real & dilate(edge)).sum((1, 2))
    counts = edge.sum((1, 2)) + real.sum((1, 2))
    metrics = dict(n=len(iou), iou=iou.mean(), mae=float(mae.mean()), contour=hits.sum()/counts.sum().clip(min=1))
    return metrics, iou, mae, hits, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--encoder", action="append", default=[], metavar="NAME=CHECKPOINT")
    parser.add_argument("--flow", action="append", default=[], metavar="NAME=ENCODER:CHECKPOINT")
    parser.add_argument("--steps", type=int, default=8, help="Flow integration steps")
    parser.add_argument("--draws", type=int, default=0, help="Extra pairs of random, disjoint reference sets")
    parser.add_argument("--previous", type=Path, default=Path("runs/paired-film"))
    parser.add_argument("--original", type=Path, default=CACHE / "erikbern-model.pickle.gz")
    parser.add_argument("--data", type=Path, default=CACHE / "bernhardsson-fonts.hdf5")
    parser.add_argument("--external-only", action="store_true")
    parser.add_argument("--reuse", action="store_true", help="Reuse fitted baseline vectors in the output directory")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(5)
    device = select_device(args.device)
    data = load(args.previous / "benchmarks/unseen/unseen.pt")
    glyphs, families = data["glyphs"], data["families"]
    n = len(glyphs)
    assert data["chars"] == CHARS and len(set(families)) == n
    assert (data["scores"] < data["cutoff"]).all()
    assert len(set(REFS + OTHER)) == 16 and set(REFS) <= set(data["refs"])
    targets = "".join(c for c in CHARS if c not in data["refs"])
    ids = torch.tensor([CHARS.index(c) for c in targets])
    ext = torch.arange(n).repeat_interleave(len(ids)), ids.repeat(n)
    main_refs, other_refs = references(glyphs, REFS), references(glyphs, OTHER)
    both = tuple(torch.cat([a, b]) for a, b in zip(main_refs, other_refs))
    draws = list(random_views(glyphs, ids, args.draws))
    if not args.external_only:
        rows, known_refs, known_targets, truth = familiar(args.data)

    with torch.no_grad():
        original, original_styles = next(models(args, None))
    checkpoint = load(args.previous / "pairs/model.pt")
    decoder = GlyphDecoder(checkpoint).to(device).eval().requires_grad_(False)
    baselines = {"published": (original.to(device).eval().requires_grad_(False), original_styles, args.original),
                 "pairs": (decoder, checkpoint["styles"], args.previous / "pairs/model.pt")}
    encoder_paths = dict(v.split("=", 1) for v in args.encoder)
    flows = dict(v.split("=", 1) for v in args.flow)
    names = [*baselines, *encoder_paths, *flows]
    if len(set(names)) != 2 + len(args.encoder) + len(args.flow):
        parser.error("Use a distinct name for each model")

    predictions, embeddings, alternatives, known = {}, {}, {}, {}
    results, overlaps, random_overlaps = {}, {}, {}
    all_styles = {}
    for name in names:
        net, flow = decoder, None
        if name in baselines:
            net, table, path = baselines[name]
            cache = args.out / f"{name}-fits-{args.draws}.pt"
            if args.reuse and cache.exists():
                saved = load(cache)
                assert saved["mtime"] == path.stat().st_mtime_ns
                assert torch.equal(saved["ids"], torch.stack([both[1]] + [x[1] for x, _ in draws]))
                assert saved["families"] == families
                vectors, seconds = saved["styles"], saved["seconds"]
            else:
                vectors = []
                batches = [both] + [x for x, _ in draws]
                for images, chars in batches:
                    start = time.perf_counter()
                    vectors.append(fit_styles(net, table.mean(0).to(device), images.to(device),
                                              torch.eye(len(CHARS), device=device)[chars.flatten().to(device)]))
                    if len(vectors) == 1:
                        seconds = time.perf_counter() - start
                save(cache, dict(mtime=path.stat().st_mtime_ns, ids=torch.stack([x[1] for x in batches]),
                                 families=families, styles=vectors, seconds=seconds))
            if not args.external_only:
                known[name] = table[rows]
        elif name in encoder_paths:
            from encoder import FontEncoder
            encoder = FontEncoder()
            state = load(encoder_paths[name])
            encoder.load_state_dict(state["encoder"])
            if "joint_decoder" in state:
                net = spatial_decoder().to(device).eval().requires_grad_(False)
                net.load_state_dict(state["joint_decoder"])
            encoder.to(device).eval()
            start = time.perf_counter()
            vectors = [encode(encoder, both, device)]
            seconds = time.perf_counter() - start
            vectors.extend(encode(encoder, view, device) for view, _ in draws)
            if not args.external_only:
                known[name] = encode(encoder, known_refs, device)
        else:
            from encoder_flow import GlyphFlow
            parent, path = flows[name].split(":", 1)
            assert parent in encoder_paths
            flow = GlyphFlow()
            state = load(path)
            assert Path(state["config"]["encoder"]).resolve() == Path(encoder_paths[parent]).resolve()
            flow.load_state_dict(state["flow"])
            flow.to(device).eval()
            vectors = all_styles[parent]
            seconds = results[parent]["encode_two_views_seconds"]
            if not args.external_only:
                known[name] = known[parent]

        all_styles[name] = vectors
        embeddings[name], alternatives[name] = vectors[0].chunk(2)
        start = time.perf_counter()
        pred = predict(net, embeddings[name], ext, device, flow, args.steps)
        decode_seconds = time.perf_counter() - start
        metrics, *per_char = scores(pred, glyphs[ext])
        iou, mae, hits, counts = (v.reshape(n, -1) for v in per_char)
        overlaps[name] = iou.mean(1)
        by_family = {f: dict(iou=float(a.mean()), mae=float(b.mean()), contour=h.sum()/c.sum().clip(min=1))
                     for f, a, b, h, c in zip(families, iou, mae, hits, counts)}
        result = dict(external=metrics, retrieval=retrieval(embeddings[name], alternatives[name]),
                      encode_two_views_seconds=seconds, decode_seconds=decode_seconds, by_family=by_family)
        predictions[name] = (pred * 255).round().byte().view(n, len(ids), 64, 64)
        if draws:
            matches, per_draw = [], []
            for (_, target), styles in zip(draws, vectors[1:], strict=True):
                a, b = styles.chunk(2)
                matches.append(retrieval(a, b)["correct"])
                p = predict(net, a, target, device, flow, args.steps)
                iou = scores(p, glyphs[target])[1]
                face = target[0].numpy()
                per_draw.append(np.bincount(face, weights=iou) / np.bincount(face))
            random_overlaps[name] = np.mean(per_draw, axis=0)
            result["random"] = dict(matches=matches, total=n*len(draws), iou=random_overlaps[name].mean())
        if not args.external_only:
            p = predict(net, known[name], known_targets, device, flow, args.steps)
            result["familiar_lookup" if name in baselines else "familiar_eight"] = scores(p, truth)[0]
        results[name] = result
        print(name, {k: v for k, v in result.items() if k != "by_family"}, flush=True)

    def comparisons(values):
        pairs = {}
        for i, name in enumerate(names):
            for other in names[:i]:
                diff = values[name] - values[other]
                pairs[f"{name} vs {other}"] = dict(difference=diff.mean(), wins=int((diff > 0).sum()),
                                                   ci95_half_width=1.96 * diff.std(ddof=1) / np.sqrt(n))
        return pairs

    report = dict(refs=REFS, retrieval_refs=OTHER, targets=targets, families=n, flow_steps=args.steps,
                  models=results, external_iou=comparisons(overlaps),
                  random_iou=comparisons(random_overlaps) if draws else {})
    save(args.out / "predictions.pt", dict(refs=REFS, other_refs=OTHER, chars=CHARS, targets=targets,
                                           families=families, faces=data["faces"], glyphs=glyphs,
                                           predictions=predictions, embeddings=embeddings,
                                           other_embeddings=alternatives))
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
