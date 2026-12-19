"""Verify the frozen set and independently recompute audited similarity scores."""
import json
from pathlib import Path

import h5py
import torch

from unseen import CACHE, CHARS, IDS, REFS, signatures


torch.set_num_threads(3)
audit = json.loads(Path("audit.json").read_text())
primary = torch.load("unseen.pt", weights_only=True, map_location="cpu")
pilot = torch.load("pilot.pt", weights_only=True, map_location="cpu")
n = audit["counts"]["kept"]
assert primary["glyphs"].shape == (n, 62, 64, 64)
assert primary["glyphs"].dtype == torch.uint8
assert primary["chars"] == CHARS and primary["refs"] == REFS
assert primary["families"] == pilot["families"] and len(set(primary["families"])) == n
assert len(set(REFS)) == 12 and not set("QRE").intersection(REFS)
assert torch.all(primary["scores"] < primary["cutoff"])
assert len(audit["family_details"]) == audit["families"]
a, b = signatures(primary["glyphs"]), signatures(pilot["glyphs"])
pairs = (a @ a.T / 12).triu(diagonal=1)
assert float(pairs.max()) < primary["cutoff"]
assert ((a*b).sum(1)/12 >= primary["cutoff"]).all()
print("Retained", n, "max similarity to training", primary["scores"].max().item(),
      "max internal similarity", float(pairs.max()), "min same-face similarity", float(((a*b).sum(1)/12).min()))
with h5py.File(CACHE / "bernhardsson-fonts.hdf5", "r") as handle:
    rows = handle["fonts"]
    assert len(rows) == audit["training_faces"]
    data = torch.load(CACHE / "glyphs.pt", weights_only=True, map_location="cpu")
    assert torch.equal(data["glyphs"][primary["pilot_index"]], pilot["glyphs"])
    lookup = {(f, name): i for i,(f, name) in enumerate(zip(data["families"], data["faces"]))}
    details = [row for row in audit["family_details"] if row["decision"] == "kept"]
    sources = []
    matches = []
    for i, row in enumerate(details):
        assert row["family"] == primary["families"][i]
        if row["closest_view"] == "pilot":
            sources.append(data["glyphs"][lookup[row["family"], row["closest_face"]]])
        else:
            sources.append(primary["glyphs"][i])
        matches.append(torch.from_numpy(rows[row["nearest_training_row"]]))
    x, y = [signatures(torch.stack(items)).reshape(n, len(REFS), -1) for items in (sources, matches)]
    recomputed = torch.nn.functional.cosine_similarity(x,y,dim=2).mean(1)
    torch.testing.assert_close(recomputed, primary["scores"], atol=1e-5, rtol=0.)
    print("Maximum score discrepancy", float((recomputed-primary["scores"]).abs().max()))
    print("Training rows", len(rows), "Google refs", len(IDS), "unseen targets", n*(62-len(IDS)))
