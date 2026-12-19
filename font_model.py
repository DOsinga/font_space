import torch
from torch import nn
from torch.nn import functional as F

from prepare import CHARS, SIZE

REFERENCES = 8


def block(in_channels, out_channels, stride=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride, 1), nn.SiLU())


class GlyphModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.references = nn.Sequential(
            nn.Conv2d(1, 24, 4, stride=4), nn.SiLU(), nn.Conv2d(24, 64, 4, stride=4)
        )
        self.characters = nn.Embedding(len(CHARS), 64)
        self.ref_positions = nn.Parameter(torch.randn(16, 64) * 0.02)
        self.target_positions = nn.Parameter(torch.randn(64, 64) * 0.02)
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.time = nn.Sequential(nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, 64))
        self.register_buffer("templates", torch.zeros(len(CHARS), 1, SIZE, SIZE))
        self.down32 = block(8, 24)
        self.down16 = block(24, 48, 2)
        self.down8 = block(48, 64, 2)
        self.middle = nn.Sequential(block(64, 64), block(64, 64))
        self.up16 = block(112, 48)
        self.up32 = block(72, 32)
        self.output = nn.Conv2d(32, 4, 3, padding=1)

    def condition(self, glyphs, reference_ids, target_ids):
        batch, count, _, _ = glyphs.shape
        refs = self.references(glyphs.reshape(-1, 1, SIZE, SIZE))
        refs = refs.flatten(2).transpose(1, 2).reshape(batch, count, 16, 64)
        refs = refs + self.characters(reference_ids).unsqueeze(2) + self.ref_positions
        refs = refs.flatten(1, 2)
        queries = self.characters(target_ids).unsqueeze(1) + self.target_positions
        return (queries + self.attention(queries, refs, refs, need_weights=False)[0]).transpose(1, 2).reshape(-1, 64, 8, 8)

    def forward(self, image, time, condition, template):
        time = time[:, None]
        angles = time * image.new_tensor([6.2831853, 12.5663706])
        time = self.time(torch.cat([time, angles.sin(), angles.cos()], dim=1))
        x32 = self.down32(F.pixel_unshuffle(torch.cat([image, template], dim=1), 2))
        x16 = self.down16(x32)
        x8 = self.down8(x16) + condition + time[:, :, None, None]
        x8 = x8 + self.middle(x8)
        x16 = self.up16(torch.cat([F.interpolate(x8, scale_factor=2, mode="nearest"), x16], dim=1))
        x32 = self.up32(torch.cat([F.interpolate(x16, scale_factor=2, mode="nearest"), x32], dim=1))
        return F.pixel_shuffle(self.output(x32), 2)


@torch.no_grad()
def sample(model, references, reference_ids, targets, kind, noise, steps):
    condition = model.condition(references, reference_ids, targets)
    template = model.templates[targets]
    if kind == "direct":
        return model(torch.zeros_like(noise), noise.new_zeros(len(noise)), condition, template).sigmoid()
    image = template + 0.5 * noise
    for step in range(steps):
        t = image.new_full((len(image),), step / steps)
        image = image + model(image, t, condition, template) / steps
    return ((image + 1) / 2).clamp(0, 1)
