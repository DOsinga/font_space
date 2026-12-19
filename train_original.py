"""Reproduce the training loop from github.com/erikbern/deep-fonts in PyTorch."""

import argparse
import json
import math
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn


RATES = (1.0, 0.3, 0.1, 0.03, 0.01)
BATCH = 512


def build_model(faces):
    styles = nn.Embedding(faces, 40)
    nn.init.xavier_uniform_(styles.weight)
    layers = []
    widths = (102, 1024, 1024, 1024, 1024, 4096)
    for a, b in zip(widths, widths[1:]):
        layer = nn.Linear(a, b)
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
        layers.append(layer)
        if b != 4096:
            layers.append(nn.LeakyReLU(0.01))
    return styles, nn.Sequential(*layers)


def blur_basis(device):
    # SciPy's reflect mode repeats the edge pixel, unlike torch's reflect padding.
    basis = torch.zeros(5, 64, 64)
    x = torch.arange(64)
    for distance in range(5):
        for delta in {distance, -distance}:
            i = x + delta
            i = torch.where(i < 0, -i - 1, torch.where(i >= 64, 127 - i, i))
            basis[distance, x, i] += 1
    return basis.flatten(1).to(device)


def gaussian_weights(sigma):
    d = np.arange(5)
    weights = np.exp(-0.5 * (d / np.maximum(sigma[:, None], 1e-8)) ** 2)
    weights[d > np.floor(4 * sigma[:, None] + 0.5)] = 0
    weights /= 1 + 2 * weights[:, 1:].sum(axis=1, keepdims=True)
    return torch.from_numpy(weights.astype(np.float32))


def blur(images, weights, basis):
    kernel = (weights @ basis).view(-1, 64, 64)
    # The original gaussian_filter used uint8 output after each separable pass.
    first = torch.bmm(kernel, images.float()).floor_()
    return torch.bmm(first, kernel.transpose(1, 2)).floor_().flatten(1).div_(255)


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    args.run.mkdir(parents=True, exist_ok=True)
    latest = args.run / "latest.pt"
    if latest.exists() != args.resume:
        parser.error("Use --resume for an existing run, or choose an empty run directory")

    start = time.monotonic()
    torch.set_num_threads(6)
    torch.manual_seed(29)
    rng = np.random.default_rng(29)
    with h5py.File(args.data, "r") as source:
        dataset = source["fonts"]
        if dataset.shape[1:] != (62, 64, 64) or dataset.dtype != np.uint8:
            raise ValueError(f"Unexpected data {dataset.shape}, {dataset.dtype}")
        faces = len(dataset)
        glyphs = torch.from_numpy(dataset[:]).view(-1, 64, 64)
    order = np.random.RandomState(0).permutation(len(glyphs))
    test, train = np.split(order, [math.ceil(len(order) * 0.1)])
    print(f"{device} · {faces:,} faces · {len(train):,} train · {len(test):,} test", flush=True)
    styles, decoder = build_model(faces)
    decoder.to(device)
    styles.to(device)
    alphabet = torch.eye(62, device=device)
    basis = blur_basis(device)
    weights = [styles.weight, *[p for p in decoder.parameters() if p.ndim == 2]]
    biases = [p for p in decoder.parameters() if p.ndim == 1]
    optimizer = torch.optim.SGD([{"params": weights, "weight_decay": 2e-7}, {"params": biases}],
                                lr=RATES[0], momentum=0.9, nesterov=True)
    stage = stage_epoch = epoch = 0
    previous = best = math.inf
    elapsed = train_seconds = 0.0
    if args.resume:
        ck = torch.load(latest, weights_only=True, map_location="cpu")
        decoder.load_state_dict(ck["decoder"])
        styles.load_state_dict({"weight": ck["styles"]})
        optimizer.load_state_dict(ck["optimizer"])
        stage, stage_epoch, epoch = ck["stage"], ck["stage_epoch"], ck["epoch"]
        previous, best = ck["previous"], ck["best"]
        elapsed, train_seconds = ck["elapsed"], ck["train_seconds"]
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"])
        if device.type == "mps":
            torch.mps.set_rng_state(ck["mps_rng"])
        del ck
    print(f"Setup took {time.monotonic() - start:.2f}s · {sum(p.numel() for p in decoder.parameters()):,} decoder parameters", flush=True)

    def run_split(indices, training):
        pairs = torch.from_numpy(rng.permutation(indices))
        blur_kernels = gaussian_weights(rng.random(len(indices)))
        losses = []
        with torch.set_grad_enabled(training):
            for step, (ids, kernel) in enumerate(zip(pairs.split(BATCH), blur_kernels.split(BATCH)), 1):
                images = glyphs.index_select(0, ids).to(device)
                target = blur(images, kernel.to(device), basis)
                font, char = torch.stack([ids // 62, ids % 62]).to(device)
                style = styles(font)
                if training:
                    style = style + torch.randn_like(style) * 0.03
                prediction = decoder(torch.cat([style, alphabet[char]], dim=1)).sigmoid()
                loss = nn.functional.l1_loss(prediction, target)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                losses.append(loss.detach() * len(ids))
                if epoch == 0 and training and step in (100, 1000, 3000):
                    print(f"First epoch · {step} batches · MAE {loss.item():.5f} · {time.monotonic()-t0:.1f}s", flush=True)
        return torch.stack(losses).sum().item() / len(indices)

    while stage < len(RATES):
        t0 = time.monotonic()
        rate = RATES[stage]
        train_mae = run_split(train, True)
        trained = time.monotonic() - t0
        train_seconds += trained
        test_mae = run_split(test, False)
        if not math.isfinite(train_mae + test_mae):
            raise RuntimeError(f"Nonfinite loss at epoch {epoch + 1}")
        epoch += 1
        stage_epoch += 1
        advance = stage_epoch >= 5 and test_mae > previous
        duration = time.monotonic() - t0
        elapsed += duration
        record = dict(epoch=epoch, rate=rate, stage_epoch=stage_epoch, train_mae=train_mae,
                      test_mae=test_mae, train_seconds=train_seconds, seconds=duration, elapsed=elapsed,
                      advance=advance)
        print(f"Epoch {epoch:3} · lr {rate:g} · train {train_mae:.6f} · test {test_mae:.6f} · "
              f"{duration:.1f}s · total {elapsed:.1f}s" + (" · stage complete" if advance else ""), flush=True)
        previous = test_mae
        if advance:
            stage += 1
            stage_epoch = 0
            previous = math.inf
            if stage < len(RATES):
                # Lasagne stores the velocity scaled by the learning rate, PyTorch does not.
                for state in optimizer.state.values():
                    state["momentum_buffer"].mul_(rate / RATES[stage])
                for group in optimizer.param_groups:
                    group["lr"] = RATES[stage]
        model = dict(styles=styles.weight.detach().cpu(), decoder={k: v.cpu() for k,v in decoder.state_dict().items()},
                     epoch=epoch, test_mae=test_mae, train_seconds=train_seconds, elapsed=elapsed)
        if test_mae < best:
            best = test_mae
            save(args.run / "best.pt", model)
        if not advance:
            save(args.run / "model.pt", model)
        save(latest, dict(**model, optimizer=optimizer.state_dict(), stage=stage, stage_epoch=stage_epoch,
                          previous=previous, best=best, rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                          mps_rng=torch.mps.get_rng_state() if device.type == "mps" else None))
        with (args.run / "history.jsonl").open("a") as log:
            print(json.dumps(record), file=log)
    print(f"Finished {epoch} epochs in {elapsed:.1f}s including validation · best blurred MAE {best:.6f}", flush=True)


if __name__ == "__main__":
    main()
