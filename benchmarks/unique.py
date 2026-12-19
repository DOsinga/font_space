"""Find every face with a close relative using only the original training split."""

import argparse
import ctypes
import json
import math
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import h5py
import numpy as np


def training_mask(n):
    train = np.ones(n * 62, dtype=bool)
    test = np.random.RandomState(0).permutation(n * 62)[:math.ceil(n * 62 * .1)]
    train[test] = False
    return train.reshape(n, 62)


def binary_glyphs(data, train):
    packed = np.empty((len(data), 62, 64), np.uint64)
    for i in range(0, len(data), 256):
        block = slice(i, i + 256)
        ink = (data[block] > 127) & train[block, :, None, None]
        packed[block] = np.packbits(ink, axis=3).view(np.uint64).squeeze(3)
    return packed


def screen(lib, train, packed, workers):
    n = len(train)
    bits = np.packbits(train, axis=1, bitorder='little').view('<u8').astype(np.uint64)
    area = np.pad(np.bitwise_count(packed).sum(2, dtype=np.int32), ((0, 0), (0, 2))).astype(np.float32)
    inverse = np.reciprocal(np.maximum(1, area))
    args = [array.ctypes.data for array in (bits, area, inverse, packed)]

    def block(i):
        matches = np.full(n, -1, np.int32)
        count = lib.screen(i, min(i + 256, n), n, *args, matches.ctypes.data)
        return count, matches

    witness = np.full(n, -1, np.int32)
    checked = 0
    with ThreadPoolExecutor(workers) as pool:
        for count, matches in pool.map(block, range(0, n, 256)):
            checked += count
            np.maximum(witness, matches, out=witness)
    return witness, checked


def direct_scores(i, j, train, packed):
    scores = []
    for k in range(0, len(i), 256):
        a, b = i[k:k + 256], j[k:k + 256]
        x, y = packed[a], packed[b]
        common = train[a] & train[b]
        both = np.bitwise_count(x & y).sum(2)
        either = np.bitwise_count(x | y).sum(2)
        scores.append((both / either.clip(min=1) * common).sum(1) / common.sum(1))
    return np.concatenate(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path,
                        default=Path.home() / 'Library/Caches/font-completion/bernhardsson-fonts.hdf5')
    parser.add_argument('--out', type=Path, default=Path.cwd())
    parser.add_argument('--retrieval', type=Path, help='Optional analysis.npz from the earlier retrieval study')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    start = monotonic()
    with h5py.File(args.data) as data:
        dataset = data['fonts']
        n = len(dataset)
        train = training_mask(n)
        assert train.sum(1).min() > 31
        packed = binary_glyphs(dataset, train)
    print(f'Loaded {n:,} faces in {monotonic() - start:.1f}s', flush=True)
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        path = Path(temp).resolve() / 'screen.so'
        subprocess.run(['c++', '-O3', '-std=c++20', '-ffast-math', '-fPIC', '-shared',
                        str(Path(__file__).with_name('screen.cpp')), '-o', str(path)], check=True)
        lib = ctypes.CDLL(str(path))
        lib.screen.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 5
        lib.screen.restype = ctypes.c_int64
        witness, checked = screen(lib, train, packed, args.workers)
        excluded = np.flatnonzero(witness >= 0)
        assert (excluded != witness[excluded]).all()
        scores = direct_scores(excluded, witness[excluded], train, packed)
        assert scores.min() >= .80 - 1e-12
        rng = np.random.default_rng(42)
        anchors = rng.choice(excluded, 64, replace=False)
        subset = np.unique(np.r_[anchors, witness[anchors], rng.choice(n, 128, replace=False)])
        small = train[subset], packed[subset]
        small_witness, _ = screen(lib, *small, 1)
        a, b = np.triu_indices(len(subset), 1)
        related = direct_scores(a, b, *small) >= .80 - 1e-12
        expected = np.unique(np.r_[a[related], b[related]])
        assert np.array_equal(expected, np.flatnonzero(small_witness >= 0))
    keep = witness < 0
    test = ~train
    report = dict(faces=n, total_pairs=n*(n-1)//2, pairs_passing_area_bound=checked,
                  min_shared_lower_bound=int(2*train.sum(1).min()-62),
                  kept_faces=int(keep.sum()), excluded_faces=len(excluded),
                  kept_test_glyphs=int(test[keep].sum()), kept_test_Q=int(test[keep, 16].sum()),
                  excluded_test_glyphs=int(test[~keep].sum()), min_witness_iou=float(scores.min()),
                  brute_force_pairs=len(a), brute_force_related=int(related.sum()))
    if args.retrieval:
        old = np.load(args.retrieval)
        f, c, use = old['f'], old['c'], old['use']
        assert np.array_equal(np.flatnonzero(test), f*62+c)
        assert not keep[f[use]].any()
        previous = np.unique(f[use])
        report.update(previously_matched_faces_removed=len(previous), previously_retrieved_removed=int(use.sum()),
                      additional_excluded_test_glyphs=int(test[~keep].sum() - test[previous].sum()),
                      original_spatial_iou=float(old['stats'][keep[f], 0].mean()))
    report.update(seconds=monotonic() - start)
    np.save(args.out / 'unique.npy', keep)
    np.save(args.out / 'witness.npy', witness)
    (args.out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
