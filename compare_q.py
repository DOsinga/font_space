import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from embed import FontDecoder, load_font_data
from prepare import CHARS, SIZE
from train import select_device


def dilate(mask, radius):
    return F.max_pool2d(mask.float(), 2 * radius + 1, stride=1, padding=radius).bool()


def compare(model, styles, data, held_out, device):
    q, o = CHARS.index("Q"), CHARS.index("O")
    position = torch.arange(SIZE, device=device)[None, None, :, None]
    letter = torch.eye(len(CHARS), device=device)[q].expand(512, -1)
    characters = torch.tensor([q, o])
    totals = torch.zeros(7, device=device)
    with torch.no_grad():
        for rows in held_out.split(512):
            ids = rows.to(device)
            shape = data[rows[:, None], characters].to(device) > 127
            actual, comparison = shape[:, :1], shape[:, 1:]
            predicted = model(torch.cat([styles[ids], letter[:len(rows)]], dim=1)).reshape(-1, 1, SIZE, SIZE) > 0
            actual_edge = actual & dilate(~actual, 1)
            predicted_edge = predicted & dilate(~predicted, 1)
            bottom = (position * comparison).amax(dim=(2, 3), keepdim=True)
            tail_region = (~dilate(comparison, 2)) & (position >= bottom - 8)
            tail = actual & tail_region
            eligible = (tail.sum(dim=(1, 2, 3)) >= 8) & (comparison.sum(dim=(1, 2, 3)) >= 25)
            tail &= eligible[:, None, None, None]
            output_tail = predicted & tail_region & eligible[:, None, None, None]
            totals += torch.stack([
                (predicted_edge & dilate(actual_edge, 1)).sum(), predicted_edge.sum(),
                (actual_edge & dilate(predicted_edge, 1)).sum(), actual_edge.sum(),
                (tail & output_tail).sum(), (tail | output_tail).sum(), tail.sum(),
            ])
    hit_edge, pred_edge, covered_edge, true_edge, hit_tail, union_tail, true_tail = totals.cpu().tolist()
    precision = hit_edge / max(1, pred_edge)
    recall = covered_edge / max(1, true_edge)
    return 2 * precision * recall / max(1e-8, precision + recall), hit_tail / max(1, union_tail), hit_tail / max(1, true_tail)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()
    device = select_device("auto")
    torch.set_num_threads(6)
    data = load_font_data(args.data)
    split = torch.rand(len(data["faces"]), len(CHARS), generator=torch.Generator().manual_seed(29)).argsort(dim=1)
    indices = torch.where((split[:, -8:] == CHARS.index("Q")).any(dim=1))[0]
    print(f"{len(indices):,} held-out Q glyphs", flush=True)
    for path in args.checkpoints:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["faces"] != data["faces"]:
            parser.error(f"{path} was trained on different data")
        model = FontDecoder().to(device)
        model.load_state_dict(checkpoint["decoder"])
        f1, tail_iou, tail_recall = compare(model.eval(), checkpoint["styles"].to(device), data["glyphs"], indices, device)
        print(f"{path.parent.name} · Q boundary F1 {f1:.3f} · tail-region IoU {tail_iou:.3f} · "
              f"tail ink recall {tail_recall:.3f}", flush=True)


if __name__ == "__main__":
    main()
