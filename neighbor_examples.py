from pathlib import Path
import h5py
import numpy as np
import torch

from train_spatial import decoder
from compare_original import CACHE, CHARS, sheet, load

folder = Path("runs/neighbors")
rows = np.load(folder / 'analysis.npz')
use = rows['use'] & ~rows['identical']
sample = 'QJgRfj4QyWa7'
rng = np.random.default_rng(16)
picks = [rng.choice(np.flatnonzero(use & (rows['c'] == CHARS.index(ch)))) for ch in sample]
f,c,d = [rows[key][picks] for key in ('f','c','donor')]
with h5py.File(CACHE / "bernhardsson-fonts.hdf5", "r") as source:
    data = source["fonts"]
    true = np.stack([data[i,j] for i,j in zip(f,c)])
    retrieved = np.stack([data[i,j] for i,j in zip(d,c)])
with torch.inference_mode():
    torch.set_num_threads(3)
    checkpoint = load("runs/spatial-matched/model.pt")
    net = decoder()
    net.load_state_dict(checkpoint["decoder"])
    x = torch.cat([checkpoint["styles"][f],torch.eye(62)[c]],1)
    p = net(x).sigmoid().reshape(-1,64,64)
    out = (255*p).round().byte().numpy()
    assert not (retrieved == true).all((1,2)).any()
    a = true>127
    mask = p.numpy()>.5
    iou = (a & mask).sum((1,2))/(a | mask).sum((1,2)).clip(min=1)
    assert np.allclose(rows['stats'][picks,0],iou,atol=.002)
    print(rows['stats'][picks][:,[0,2]])
    lines = []
    for label,tiles in [('Actual letter',true),('Model',out),('Nearest match',retrieved)]:
        lines.append((label,np.hstack([np.pad(t,((0,0),(0,10))) for t in tiles])))
    sheet(lines,'Held-out letters with a close but nonidentical match',sample).save(folder / 'examples.png')
