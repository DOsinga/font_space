"""Run from the project root with the project's Python environment."""
from pathlib import Path
import json
import math
import time

import h5py
import numpy as np
import torch

from train_spatial import decoder
from compare_original import CACHE, CHARS, dilate, load

HERE = Path("runs/neighbors")
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'


def candidates(styles):
    x = styles.to(DEVICE)
    lengths = x.square().sum(1)
    result = []
    for ids in torch.arange(len(x)).split(512):
        ii = ids.to(DEVICE)
        distance = lengths[None] - 2 * (x[ii] @ x.T)
        distance[torch.arange(len(ii), device=DEVICE), ii] = torch.inf
        result.append(distance.topk(8, largest=False).indices.cpu())
    return torch.cat(result).numpy()


def similarities(glyphs, train, near):
    n = len(glyphs)
    packed = np.empty((n, 62, 64), np.uint64)
    size = np.empty((n, 62), np.int32)
    for i in range(0,n,256):
        block = slice(i,i+256)
        ink = (glyphs[block] > 127) & train[block, :, None, None]
        packed[block] = np.packbits(ink, axis=3).view(np.uint64).squeeze(3)
        size[block] = np.bitwise_count(packed[block]).sum(2)
    scores = []
    for i in range(0,n,256):
        block = slice(i, i+256)
        ids = near[block]
        shared = train[block,None] & train[ids]
        both = np.bitwise_count(packed[block,None] & packed[ids]).sum(3,dtype=np.int32)
        union = size[block,None] + size[ids] - both
        scores.append(((both / union.clip(min=1)) * shared).sum(2) / shared.sum(2).clip(min=1))
    return np.concatenate(scores)


def q_stats(predicted, actual, o):
    row = np.arange(64)[None,:,None]
    bottom = (o * row).max((1,2),keepdims=True)
    region = ~dilate(dilate(o)) & (row >= bottom - 8)
    eligible = ((region & actual).sum((1,2)) >= 8) & (o.sum((1,2)) >= 25)
    y, t = (region & predicted)[eligible], (region & actual)[eligible]
    hit = (y & t).sum((1,2))
    return dict(eligible=len(hit), iou=float(hit.sum()/(y|t).sum()), recall=float(hit.sum()/t.sum()),
                precision=float(hit.sum()/y.sum()), misses=int((hit==0).sum()))


@torch.inference_mode()
def main():
    HERE.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    torch.set_num_threads(5)
    ck = load("runs/spatial-matched/model.pt")
    n = len(ck["styles"])
    train = np.ones(n*62, dtype=bool)
    train[np.random.RandomState(0).permutation(n*62)[:math.ceil(n*62*.1)]] = False
    train = train.reshape(n,62)
    f,c = np.where(~train)
    near = candidates(ck["styles"])
    assert not (near == np.arange(n)[:,None]).any()
    print("Neighbors", time.monotonic()-start, flush=True)
    with h5py.File(CACHE / "bernhardsson-fonts.hdf5", "r") as source:
        glyphs = source["fonts"][:]
    sim = similarities(glyphs,train,near)
    scores = np.where(train[near[f],c[:,None]],sim[f],-1.)
    donor = near[f,scores.argmax(1)]
    use = scores.max(1) >= .8
    assert train[donor[use],c[use]].all() and (f[use] != donor[use]).all()
    print("Selected",use.sum(),"of",len(f),time.monotonic()-start,flush=True)
    net = decoder()
    net.load_state_dict(ck["decoder"])
    net.eval().to(DEVICE)
    letters = torch.eye(62)
    identical, reports, tails = [], [], []
    for i in range(0,len(f),512):
        b = slice(i,i+512)
        inp = torch.cat([ck['styles'][f[b]],letters[c[b]]],dim=1)
        p = net(inp.to(DEVICE)).sigmoid().cpu().numpy().reshape(-1,64,64)
        source = glyphs[f[b],c[b]]
        target = source.astype(np.float32)/255
        best = p.copy()
        picked = use[b]
        neighbor = glyphs[donor[b][picked],c[b][picked]]
        best[picked] = neighbor.astype(np.float32)/255
        same = np.zeros(len(source),bool)
        same[picked] = (neighbor == source[picked]).all((1,2))
        identical.append(same)
        t = target > .5
        pred = []
        for prob in (p,best):
            y = prob > .5
            iou = (y&t).sum((1,2))/(y|t).sum((1,2)).clip(min=1)
            pred.extend([iou, np.abs(prob-target).mean((1,2))])
        reports.append(np.stack(pred,1))
        q = c[b] == CHARS.index("Q")
        tails.append(np.stack([p[q]>.5,best[q]>.5],1))
    equal = np.concatenate(identical)
    stats = np.concatenate(reports)
    results = {}
    for key,subset in [('full',np.ones(len(f),bool)), ('retrieved',use), ('exact',equal), ('nonexact_retrieved',use&~equal), ('rest_of_test',~equal), ('no_donor',~use)]:
        a,mae,y,err = stats[subset].mean(0)
        results[key] = dict(count=int(subset.sum()), base_iou=a, iou=y, base_mae=mae, mae=err,
                            wins=int((stats[subset,2]>stats[subset,0]).sum()),losses=int((stats[subset,2]<stats[subset,0]).sum()))
    q = c == CHARS.index('Q')
    truth = glyphs[f[q],c[q]]>127
    o = glyphs[f[q],CHARS.index("O")]>127
    for label,yp in zip(('q_before','q_after'),np.concatenate(tails).transpose(1,0,2,3)):
        results[label] = q_stats(yp,truth,o)
    print(json.dumps(results,indent=2))
    (HERE/'scores.json').write_text(json.dumps(results,indent=2))
    np.savez_compressed(HERE/'analysis.npz',f=f,c=c,donor=donor,similarity=scores.max(1),use=use,identical=equal,stats=stats)
    print("seconds",time.monotonic()-start)


if __name__ == '__main__':
    main()
