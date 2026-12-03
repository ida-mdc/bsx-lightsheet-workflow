#!/usr/bin/env python3
"""Neuroglancer segment properties (region names) for the uint16 atlas.
The atlas stores label ids as uint16, so structure ids above 65535 are wrapped (id % 65536). Names of structures that
end up with the same label are joined and marked as ambiguous.
usage: 06_atlas_segment_properties.py STRUCTURE_CSV OUT_DIR   (writes OUT_DIR/info)"""
import csv, json, os, sys
from collections import defaultdict

csv_path, out_dir = sys.argv[1:3]
by_label = defaultdict(list)
for r in csv.DictReader(open(csv_path)):
    sid = int(r["id"]); by_label[sid % 65536].append((sid, f'{r["acronym"].strip()} — {r["name"].strip()}'))

ids, labels, descriptions = [], [], []
for k in sorted(by_label):
    items = sorted(by_label[k]); ids.append(str(k)); labels.append(" / ".join(n for _, n in items))
    if len(items) > 1:
        descriptions.append(f"label {k} stands for structure id {items[-1][0]} (stored as uint16); AMBIGUOUS: label shared by two structures")
    elif items[0][0] > 65535:
        descriptions.append(f"label {k} stands for structure id {items[0][0]} (stored as uint16)")
    else:
        descriptions.append(f"structure id {k}")
os.makedirs(out_dir, exist_ok=True)
json.dump({"@type": "neuroglancer_segment_properties", "inline": {"ids": ids, "properties": [
    {"id": "label", "type": "label", "values": labels}, {"id": "description", "type": "description", "values": descriptions}]}},
    open(os.path.join(out_dir, "info"), "w"), separators=(",", ":"), ensure_ascii=False)
print(f"{len(ids)} labels written to {out_dir}/info")
