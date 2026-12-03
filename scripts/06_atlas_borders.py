#!/usr/bin/env python3
"""Border volume per pyramid level: voxel keeps its label id if non-zero and any 6-neighbour differs, else 0.
usage: atlas_borders.py LEVEL0_ARRAY PYRAMID_ROOT OUT_ROOT"""
import os, sys, itertools, numpy as np, zarr
from zarr.codecs import ZstdCodec
from concurrent.futures import ThreadPoolExecutor
L0, PYR, OUT = sys.argv[1:4]
NL, S0 = 8, 2.5
CH = (64, 256, 256)

def border(a):
    c = a[1:-1, 1:-1, 1:-1]
    d = np.zeros(c.shape, dtype=bool)
    for ax in range(3):
        for s in (0, 2):
            idx = [slice(1, -1)] * 3; idx[ax] = slice(s, a.shape[ax] - 2 + s)
            d |= a[tuple(idx)] != c
    return np.where(d & (c != 0), c, 0).astype(np.uint16)

root = zarr.open_group(OUT, mode="w", zarr_format=3)
datasets = []
for k in range(NL):
    src = zarr.open_array(L0, mode="r") if k == 0 else zarr.open_array(f"{PYR}/{k}", mode="r")
    sh = tuple(src.shape); ch = tuple(min(c, n) for c, n in zip(CH, sh))
    arr = root.create_array(str(k), shape=sh, chunks=ch, dtype="uint16", fill_value=0,
                            chunk_key_encoding={"name": "v2", "separator": "/"}, compressors=ZstdCodec(level=3))
    def work(o, src=src, arr=arr, sh=sh, ch=ch):
        lo = [max(0, i - 1) for i in o]; hi = [min(n, i + c + 1) for i, c, n in zip(o, ch, sh)]
        blk = src[tuple(slice(l, h) for l, h in zip(lo, hi))]
        pad = [(1 if i == 0 else 0, 1 if i + c >= n else 0) for i, c, n in zip(o, ch, sh)]
        blk = np.pad(blk, pad)   # outside the volume counts as background (label 0)
        sl = tuple(slice(i, min(i + c, n)) for i, c, n in zip(o, ch, sh))
        arr[sl] = border(blk)
    offs = list(itertools.product(*[range(0, n, c) for n, c in zip(sh, ch)]))
    with ThreadPoolExecutor(int(os.environ.get("NT","6"))) as ex: list(ex.map(work, offs))
    print(f"level {k} done {sh}", flush=True)
    f = 2 ** k
    datasets.append({"path": str(k), "coordinateTransformations": [
        {"type": "scale", "scale": [S0 * f] * 3}, {"type": "translation", "translation": [S0 * (f - 1) / 2] * 3}]})
root.attrs["multiscales"] = [{"version": "0.4", "name": "Allen-CCFv3-borders-2p5um", "type": "labels",
    "axes": [{"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"], "datasets": datasets}]
print("ALL DONE")
