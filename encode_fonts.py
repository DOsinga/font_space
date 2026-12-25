"""Write a row of 40 font coordinates per dataset face, with its eight reference IDs."""
import argparse
from pathlib import Path

import h5py
import torch

from compare_original import CACHE, load
from encoder import FontEncoder, sample_chars, training_mask
from paired import GlyphDecoder
from prepare import CHARS
from train import select_device
from train_original import save
from train_spatial import decoder as spatial_decoder


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--data", type=Path, default=CACHE / "bernhardsson-fonts.hdf5")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=416)
    parser.add_argument("--score", action="store_true", help="Score every withheld character")
    args = parser.parse_args()
    torch.set_num_threads(5)
    device = select_device(args.device)
    models, decoders = {}, {}
    for path in args.checkpoints:
        net = FontEncoder()
        state = load(path)
        net.load_state_dict(state["encoder"])
        models[path] = net.eval().to(device)
        if args.score:
            if "joint_decoder" in state:
                decoder = spatial_decoder()
                decoder.load_state_dict(state["joint_decoder"])
            else:
                decoder = GlyphDecoder(load(state["decoder"]))
            decoders[path] = decoder.eval().to(device)

    with h5py.File(args.data) as data:
        fonts = data["fonts"]
        rows = torch.arange(len(fonts))
        mask = training_mask(len(fonts))
        ids = sample_chars(mask, rows, 8, torch.Generator().manual_seed(args.seed))
        alphabet = torch.eye(len(CHARS), device=device)
        styles = {path: torch.empty(len(fonts), 40) for path in models}
        overlaps = {path: [] for path in decoders}
        for start in range(0, len(fonts), 256):
            section = slice(start, start + 256)
            refs = ids[section]
            glyphs = torch.from_numpy(fonts[section])
            images = glyphs[torch.arange(len(refs))[:, None], refs]
            images = images.to(device).float().div_(255)
            for path, model in models.items():
                styles[path][section] = model(images, refs.to(device)).cpu()
            if args.score:
                faces, chars = torch.where(~mask[section])
                truth = glyphs[faces, chars].flatten(1).to(device) > 127
                for path, decoder in decoders.items():
                    vectors = styles[path][section][faces].to(device)
                    pred = decoder(torch.cat([vectors, alphabet[chars.to(device)]], 1)) > 0
                    iou = (pred & truth).sum(1) / (pred | truth).sum(1).clamp_min(1)
                    overlaps[path].append(iou.cpu())
    for path, vectors in styles.items():
        assert torch.isfinite(vectors).all()
        dest = path.with_name("embeddings.pt")
        report = dict(styles=vectors, ids=ids, seed=args.seed)
        if args.score:
            iou = torch.cat(overlaps[path])
            assert len(iou) == (~mask).sum()
            report["iou"] = iou
            print(f"{path}: {len(iou):,} withheld glyphs · mean overlap {iou.mean():.3%}")
        save(dest, report)
        print(f"{dest}: {len(vectors):,} fonts × 40 dimensions")


if __name__ == "__main__":
    main()
