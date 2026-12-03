import csv, json, sys, numpy as np, zarr
CSV, ARR, OUT = sys.argv[1:4]
rows = list(csv.DictReader(open(CSV)))
ac2id = {r["acronym"].strip(): int(r["id"]) for r in rows}
paths = {int(r["id"]): [int(x) for x in r["structure_id_path"].strip("/").split("/") if x] for r in rows}
A = zarr.open_array(ARR, mode="r")          # level 2 = 10um, (z,y,x)
res = {}
for ac in ["HY", "DMH", "PH", "TU", "TM"]:
    sid = ac2id[ac]; ids = sorted(i for i, p in paths.items() if sid in p)
    lo = np.full(3, 10**9); hi = np.zeros(3, dtype=np.int64); s = np.zeros(3); n = 0; sl = np.zeros(3); nl = 0; MID = A.shape[0] // 2
    for z0 in range(0, A.shape[0], 64):
        m = np.isin(A[z0:z0 + 64], ids)
        idx = np.argwhere(m)
        if not len(idx): continue
        idx[:, 0] += z0
        lo = np.minimum(lo, idx.min(0)); hi = np.maximum(hi, idx.max(0) + 1); s += idx.sum(0); n += len(idx)
        left = idx[idx[:, 0] < MID]; sl += left.sum(0); nl += len(left)
    if not n: res[ac] = None; continue
    c = s / n
    res[ac] = {"id": sid, "ids": ids, "n_ids": len(ids), "voxels_10um": int(n),
               "bbox_zyx_0": [[int(l) * 4, int(h) * 4] for l, h in zip(lo, hi)],
               "centroid_zyx_0": [float(x) * 4 + 2 for x in c],
               "centroid_left_zyx_0": [float(x) * 4 + 2 for x in (sl / max(nl, 1))]}
    print(ac, sid, len(ids), "ids; bbox(2.5um vox z,y,x):", res[ac]["bbox_zyx_0"], "centroid:", [round(x) for x in res[ac]["centroid_zyx_0"]])
json.dump(res, open(OUT, "w"))
