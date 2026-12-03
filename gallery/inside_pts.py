"""Find a voxel inside each region (left hemisphere) closest to the region centroid.
usage: inside_pts.py ATLAS_LEVEL2_ARRAY REGIONS_JSON OUT_JSON"""
import json, numpy as np, zarr, sys
a=zarr.open_array(sys.argv[1],mode="r"); print(a.shape, a.dtype, flush=True)
reg=json.load(open(sys.argv[2])); f=4; res={}
half=a.shape[0]//2          # left hemisphere = first half of the first (left-right) axis
lab=a[:half]                # (570,800,1320)
for k,v in reg.items():
    m=np.isin(lab, np.array(v["ids"],dtype=lab.dtype)); idx=np.argwhere(m)
    c=np.array(v["c"])/f; d=((idx-c)**2).sum(1); p=idx[d.argmin()]
    res[k]={"inside_left_zyx_0":[float(q*f+(f-1)/2) for q in p], "n_vox_level2":int(len(idx)), "dist_vox_level0":float(np.sqrt(d.min())*f)}
    print(k,res[k],flush=True)
json.dump(res,open(sys.argv[3],"w"))
