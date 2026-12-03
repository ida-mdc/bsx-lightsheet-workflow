#!/usr/bin/env python3
"""Labels with gaps per pyramid level: the label id where it is NOT a border voxel, 0 on borders and background (uint16).
usage: atlas_gaps.py LEVEL0_LABELS PYRAMID_ROOT BORDER_ROOT OUT_ROOT"""
import os, sys, itertools, numpy as np, zarr
from zarr.codecs import ZstdCodec
from concurrent.futures import ThreadPoolExecutor
L0, PYR, BRD, OUT = sys.argv[1:5]
NL, S0, CH = 8, 2.5, (64, 256, 256)
root = zarr.open_group(OUT, mode="w", zarr_format=3); datasets = []
for k in range(NL):
    lab = zarr.open_array(L0, mode="r") if k == 0 else zarr.open_array(f"{PYR}/{k}", mode="r")
    bor = zarr.open_array(f"{BRD}/{k}", mode="r")
    sh = tuple(lab.shape); ch = tuple(min(c, n) for c, n in zip(CH, sh))
    arr = root.create_array(str(k), shape=sh, chunks=ch, dtype="uint16", fill_value=0,
                            chunk_key_encoding={"name": "v2", "separator": "/"}, compressors=ZstdCodec(level=3))
    def work(o, lab=lab, bor=bor, arr=arr, sh=sh, ch=ch):
        sl = tuple(slice(i, min(i + c, n)) for i, c, n in zip(o, ch, sh))
        arr[sl] = np.where(bor[sl] == 0, lab[sl], 0).astype(np.uint16)
    offs = list(itertools.product(*[range(0, n, c) for n, c in zip(sh, ch)]))
    with ThreadPoolExecutor(int(os.environ.get("NT", "6"))) as ex: list(ex.map(work, offs))
    print(f"level {k} done {sh}", flush=True)
    f = 2 ** k
    datasets.append({"path": str(k), "coordinateTransformations": [
        {"type": "scale", "scale": [S0 * f] * 3}, {"type": "translation", "translation": [S0 * (f - 1) / 2] * 3}]})
root.attrs["multiscales"] = [{"version": "0.4", "name": "Allen-CCFv3-labels-with-gaps-2p5um", "type": "labels",
    "axes": [{"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"], "datasets": datasets}]
print("GAPS DONE")
