"""Signed distance to the 50% contour, positive inside the ink and capped at four pixels."""
import ctypes
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def distance_fields(glyphs, workers=8):
    images = np.ascontiguousarray(glyphs)
    if images.dtype != np.uint8 or images.shape[-2:] != (64, 64):
        raise ValueError("Expected 64×64 uint8 glyphs")
    flat = images.reshape(-1, 64, 64)
    fields = np.empty_like(flat)
    with tempfile.TemporaryDirectory() as temp:
        library = Path(temp) / "distance.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffast-math", "-fPIC", "-shared",
                        str(Path(__file__).with_suffix(".cpp")), "-o", str(library)], check=True)
        convert = ctypes.CDLL(str(library)).distances
        convert.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        convert.restype = None

        def block(i):
            batch = flat[i:i + 1024]
            convert(batch.ctypes.data, fields[i].ctypes.data, len(batch))

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(block, range(0, len(flat), 1024)))
    return fields.reshape(images.shape)
