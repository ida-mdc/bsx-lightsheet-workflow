#!/usr/bin/env python3
"""Add label-safe pyramid levels 1..7 to the 2.5um CCF atlas (zarr v3). Writes levels + root zarr.json into OUT."""
import os, sys, json, itertools, numpy as np, zarr
from zarr.codecs import ZstdCodec
from concurrent.futures import ThreadPoolExecutor
SRC, OUT = sys.argv[1], sys.argv[2]
NL, S0 = 8, 2.5
CH = (64, 256, 256)

def mode8(a):
    """a: (2z,2y,2x) uint16 -> (z,y,x) most frequent value per 2x2x2 block, ties favour non-zero."""
    z, y, x = a.shape[0] // 2, a.shape[1] // 2, a.shape[2] // 2
    v = np.stack([a[i::2, j::2, k::2] for i in (0, 1) for j in (0, 1) for k in (0, 1)]).reshape(8, -1)
    s = np.sort(v, axis=0)
    rl = np.ones_like(s, dtype=np.float32)
    for j in range(1, 8):
        rl[j] = np.where(s[j] == s[j - 1], rl[j - 1] + 1, 1)
    score = rl - (s == 0) * 0.5
    best = np.argmax(score, axis=0)
    return np.take_along_axis(s, best[None], 0)[0].reshape(z, y, x)

START = int(os.environ.get("START", "1")); NT = int(os.environ.get("NT", "6"))
root = zarr.open_group(OUT, mode="w" if START <= 1 else "a", zarr_format=3)
prev = zarr.open_array(f"{SRC}/0", mode="r")
shapes = [tuple(prev.shape)]
for k in range(1, NL):
    shapes.append(tuple(n // 2 for n in shapes[-1]))
datasets = [{"path": "0", "coordinateTransformations": [
    {"type": "scale", "scale": [S0] * 3}, {"type": "translation", "translation": [0.0] * 3}]}]
for k in range(1, NL):
    if k < START:
        prev = root[str(k)]; f = 2 ** k
        datasets.append({"path": str(k), "coordinateTransformations": [{"type": "scale", "scale": [S0 * f] * 3}, {"type": "translation", "translation": [S0 * (f - 1) / 2] * 3}]})
        continue
    sh = shapes[k]; ch = tuple(min(c, n) for c, n in zip(CH, sh))
    arr = root.create_array(str(k), shape=sh, chunks=ch, dtype="uint16", fill_value=0,
                            chunk_key_encoding={"name": "v2", "separator": "/"}, compressors=ZstdCodec(level=3), overwrite=True)
    grid = [range(0, n, c) for n, c in zip(sh, ch)]
    def work(o, k=k, arr=arr, prev=prev, sh=sh, ch=ch):
        sl = tuple(slice(i, min(i + c, n)) for i, c, n in zip(o, ch, sh))
        src = tuple(slice(2 * s.start, 2 * s.stop) for s in sl)
        if k <= 2:   # exact decimation (atlas is 4x-repeated 10um CCF)
            arr[sl] = prev[tuple(slice(2 * s.start, 2 * s.stop, 2) for s in sl)]
        else:
            arr[sl] = mode8(prev[src])
    offs = list(itertools.product(*grid))
    with ThreadPoolExecutor(NT) as ex: list(ex.map(work, offs))
    print(f"level {k} done: shape {sh} chunks {ch} ({len(offs)} chunk tasks)", flush=True)
    prev = arr
    f = 2 ** k
    datasets.append({"path": str(k), "coordinateTransformations": [
        {"type": "scale", "scale": [S0 * f] * 3}, {"type": "translation", "translation": [S0 * (f - 1) / 2] * 3}]})
root.attrs["multiscales"] = [{"version": "0.4", "name": "Allen-CCFv3-labels-2p5um", "type": "labels",
    "axes": [{"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"], "datasets": datasets}]
print("ALL DONE")
