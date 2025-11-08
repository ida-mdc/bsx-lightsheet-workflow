#!/usr/bin/env python3
import os, re, math, argparse
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import numpy as np
import imageio.v3 as iio
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import label as cc_label, center_of_mass

# ------------------------ helpers: geometry & text ------------------------

_warned_font = False

def nonzero_centroid(a: np.ndarray):
    """(x,y) centroid of nonzero pixels; None if empty."""
    ys, xs = np.nonzero(a > 0)
    if ys.size == 0:
        return None
    return float(xs.mean()), float(ys.mean())

def rotate_cw(arr: np.ndarray) -> np.ndarray:
    """Clockwise 90° for 2D arrays."""
    return np.rot90(arr, -1)

def _rgb(color: str):
    table = {
        "cyan":    (0, 255, 255),
        "magenta": (255, 0, 255),
        "yellow":  (255, 255, 0),
        "green":   (0, 255, 0),
        "white":   (255, 255, 255),
    }
    return table.get(str(color).lower(), (255, 255, 255))

def make_labels_rgba(shape_hw, labels_xy_text, rel_size=0.015):
    """
    Rasterize labels into a transparent RGBA overlay (float 0..1).
    shape_hw = (H, W)
    labels_xy_text = list of (x, y, "TEXT")
    """
    H, W = shape_hw
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    fontsize = max(4, int(round(H * rel_size)))
    sw = max(1, fontsize // 12)

    for x, y, txt in labels_xy_text:
        bbox = dr.textbbox((0, 0), txt, font_size=fontsize, stroke_width=sw)
        tw, th = (bbox[2] - bbox[0], bbox[3] - bbox[1])
        tx = int(round(x - tw / 2))
        ty = int(round(y - th / 2))
        dr.text((tx, ty), txt, fill=(255, 255, 255, 255),
                font_size=fontsize, stroke_width=sw, stroke_fill=(0, 0, 0, 255))
    return (np.asarray(im).astype(np.float32) / 255.0)

def draw_titles(img_rgb: np.ndarray, left_text: str, right_text: str,
                left_color: str, right_color: str,
                pad: int = 10, rel_size: float = 0.04) -> np.ndarray:
    """
    Draw left/top and right/top titles with colored text + black stroke.
    rel_size is fraction of image height.
    """
    H, W = img_rgb.shape[:2]
    fontsize = max(6, int(round(H * rel_size)))

    im = Image.fromarray(img_rgb, mode="RGB")
    dr = ImageDraw.Draw(im)
    sw = max(1, fontsize // 12)

    # left
    dr.text((pad, pad), left_text,
            fill=_rgb(left_color), font_size=fontsize,
            stroke_width=sw, stroke_fill="black")

    # right (right align)
    bbox = dr.textbbox((0, 0), right_text, font_size=fontsize, stroke_width=sw)
    tw = bbox[2] - bbox[0]
    dr.text((W - tw - pad, pad), right_text,
            fill=_rgb(right_color), font_size=fontsize,
            stroke_width=sw, stroke_fill="black")

    return np.asarray(im, dtype=np.uint8)

# ------------------------ helpers: images & math ------------------------

def slugify(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in s)

def read_gray(path: Path) -> np.ndarray:
    im = iio.imread(path)
    im = np.asarray(im)
    if im.ndim == 3:
        im = im[..., :3]
        im = np.round(0.299*im[...,0] + 0.587*im[...,1] + 0.114*im[...,2]).astype(im.dtype)
    return im

def normalize_global(img: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if hi <= lo:
        hi = lo + 1e-6
    x = img.astype(np.float32)
    x = (x - lo) / (hi - lo)
    return np.clip(x, 0.0, 1.0)

def colorize(gray01: np.ndarray, color: str) -> np.ndarray:
    g = (np.clip(gray01, 0.0, 1.0) * 255.0).astype(np.uint8)
    z = np.zeros_like(g, dtype=np.uint8)
    color = str(color).lower()
    if color == "cyan":     return np.stack([z, g, g], axis=-1)
    if color == "magenta":  return np.stack([g, z, g], axis=-1)
    if color == "yellow":   return np.stack([g, g, z], axis=-1)
    if color == "green":    return np.stack([z, g, z], axis=-1)
    return np.stack([g, g, g], axis=-1)  # fallback white/gray

def screen_blend(a_rgb: np.ndarray, b_rgb: np.ndarray) -> np.ndarray:
    a = a_rgb.astype(np.float32) / 255.0
    b = b_rgb.astype(np.float32) / 255.0
    out = 1.0 - (1.0 - a) * (1.0 - b)
    return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)

def load_union_border_with_alpha(img_paths):
    """Combine any number of border/label images (black bg, white lines/text) to one RGBA float (0..1)."""
    if not img_paths:
        return None
    base = read_gray(img_paths[0]).astype(np.float32)
    for p in img_paths[1:]:
        im = read_gray(p).astype(np.float32)
        if im.shape != base.shape:
            h = min(base.shape[0], im.shape[0])
            w = min(base.shape[1], im.shape[1])
            base = base[:h, :w]
            im   = im[:h, :w]
        base = np.maximum(base, im)
    alpha = (base > 0).astype(np.float32)
    rgb   = np.stack([np.ones_like(base), np.ones_like(base), np.ones_like(base)], axis=-1)
    rgba  = np.concatenate([rgb, alpha[..., None]], axis=-1)  # (H,W,4)
    return rgba

def alpha_over(bg_rgb, fg_rgba):
    """Alpha-composite fg over bg. bg_rgb uint8, fg_rgba floats in 0..1."""
    if fg_rgba is None:
        return bg_rgb
    if fg_rgba.shape[:2] != bg_rgb.shape[:2]:
        print(f"[warn] border/label overlay skipped (shape mismatch border={fg_rgba.shape[:2]} panel={bg_rgb.shape[:2]})")
        return bg_rgb
    bg = bg_rgb.astype(np.float32) / 255.0
    fg_rgb = fg_rgba[..., :3]
    fa = fg_rgba[..., 3:4]
    out = fg_rgb * fa + bg * (1.0 - fa)
    return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)

def sample_for_percentiles(arr_list, max_pixels=8_000_000):
    sizes = [a.size for a in arr_list]
    total = sum(sizes)
    if total <= max_pixels:
        return np.concatenate([a.ravel() for a in arr_list], axis=0)
    samples = []
    for a, sz in zip(arr_list, sizes):
        take = max(1, math.floor(max_pixels * (sz / total)))
        flat = a.ravel()
        if take >= flat.size:
            samples.append(flat)
        else:
            idx = np.linspace(0, flat.size-1, num=take, dtype=np.int64)
            samples.append(flat[idx])
    return np.concatenate(samples, axis=0)

def detect_axis(path: Path) -> str | None:
    s = path.stem.lower()
    m = re.search(r'_(xy|yz|xz)(?=(_|\.|$))', s)
    return m.group(1) if m else None

def parse_kv_csv(s: str) -> dict:
    """Parse 'k1:v1,k2:v2' into dict."""
    d = {}
    if not s:
        return d
    for part in s.split(','):
        part = part.strip()
        if not part or ':' not in part:
            continue
        k, v = part.split(':', 1)
        d[k.strip()] = v.strip()
    return d

# ------------------------------- main ------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Assemble per-axis, per-channel projection panels and comparisons.")
    ap.add_argument("--projections-root", required=True)
    ap.add_argument("--dataset-ids", required=True, help="Comma list, e.g. G5111-S4,G5182-S1,G5217-S5")
    ap.add_argument("--dataset-names", required=True, help="Comma list mapped by order, e.g. BsxKO,BsxQ159K,BsxWT")
    ap.add_argument("--channels", required=True, help="Comma list (index order must match c0,c1,...)")
    ap.add_argument("--out-dir", required=True, help="Output subfolder (created inside projections-root)")
    ap.add_argument("--border-keywords", default="labels,border,borders",
                    help="Comma list of substrings to detect border/label images.")
    # text sizing & font
    ap.add_argument("--title-rel-size", type=float, default=0.12, help="Title text size as fraction of image height")
    ap.add_argument("--label-rel-size", type=float, default=0.045, help="Region label size as fraction of image height")
    # NEW: naming & colors are provided by Nextflow
    ap.add_argument("--plane-labels", default="", help="CSV: xy:NAME,yz:NAME,xz:NAME")
    ap.add_argument("--dataset-colors", default="", help="CSV: DsName:color,DsName:color")

    args = ap.parse_args()

    root = Path(args.projections_root)
    out_dir = root / args.out_dir
    out_panels_root = out_dir / "individual"
    out_comps_root  = out_dir / "comparisons"
    out_comps_region_root = out_dir / "comparisons_by_region"  # NEW (per-region)
    out_panels_root.mkdir(parents=True, exist_ok=True)
    out_comps_root.mkdir(parents=True, exist_ok=True)
    out_comps_region_root.mkdir(parents=True, exist_ok=True)   # NEW (per-region)

    ds_ids   = [s.strip() for s in args.dataset_ids.split(",") if s.strip()]
    ds_names = [s.strip() for s in args.dataset_names.split(",") if s.strip()]
    channels = [s.strip() for s in args.channels.split(",") if s.strip()]
    assert len(ds_ids) == len(ds_names), "dataset-ids and dataset-names must have same length"

    name_by_id = dict(zip(ds_ids, ds_names))
    border_keys = [k.strip().lower() for k in args.border_keywords.split(",") if k.strip()]
    AXES = ("xy","yz","xz")

    plane_by_slice = parse_kv_csv(args.plane_labels)
    if not plane_by_slice:
        plane_by_slice = {"xy": "sagittal", "yz": "coronal", "xz": "transverse"}

    color_by_name = parse_kv_csv(args.dataset_colors)  # may be empty; handled with defaults later

    # composites[axis][cidx][ds_id] = 2D float32 (max across regions)
    composites = {ax: {cidx: {} for cidx in range(len(channels))} for ax in AXES}
    # NEW (per-region): region_composites[axis][cidx][region][ds_id] = 2D float32
    region_composites = {ax: {cidx: defaultdict(dict) for cidx in range(len(channels))} for ax in AXES}

    borders_rgba = {ax: None for ax in AXES}  # union of outlines
    labels_rgba  = {ax: None for ax in AXES}  # text overlay with region acronyms

    # ---------- 1) gather & combine regions per axis/channel/dataset ----------
    for ds_id in ds_ids:
        ds_dir = root / ds_id
        if not ds_dir.exists():
            print(f"[warn] dataset dir not found: {ds_dir}")
            continue

        # gather all images (tif/png) for this dataset (exclude outputs folder)
        all_imgs = [p for ext in ("*.png","*.tif","*.tiff") for p in ds_dir.rglob(ext)
                    if out_dir not in p.parents]

        for cidx in range(len(channels)):
            region_imgs = [
                p for p in all_imgs
                if f"_c{cidx}" in p.stem
                and not any(k in p.stem.lower() for k in ("border","borders","label","labels","comparison","panel","atlas"))
            ]
            if not region_imgs:
                print(f"[warn] no region images for {ds_id} c{cidx}")
                continue

            by_axis = defaultdict(list)
            # NEW (per-region): structure by axis and region
            by_axis_region = defaultdict(lambda: defaultdict(list))

            for p in region_imgs:
                ax = detect_axis(p)
                if ax in AXES:
                    by_axis[ax].append(p)
                    # heuristic: region name is first token before '_'
                    region = p.stem.split("_")[0]
                    by_axis_region[ax][region].append(p)
                else:
                    print(f"[warn] cannot detect axis in filename, skipping: {p.name}")

            # build global (max over regions) as before
            for ax, paths in by_axis.items():
                base = None
                base_shape = None
                base_ref = None
                for rp in sorted(paths):
                    arr = read_gray(rp).astype(np.float32)
                    # rotate only raw for YZ/XZ (slices along X/Y)
                    if ax in ("yz", "xz"):
                        arr = rotate_cw(arr)
                    if base is None:
                        base = arr
                        base_shape = arr.shape
                        base_ref = rp.name
                    else:
                        if arr.shape != base_shape:
                            ds_name = name_by_id.get(ds_id, ds_id)
                            ch_name = channels[cidx]
                            raise SystemExit(
                                "[assemble] Shape mismatch while combining region projections.\n"
                                f"  dataset={ds_name}  channel={ch_name}  axis={ax}\n"
                                f"  reference: {base_ref:>28s}  {base_shape}\n"
                                f"  offending: {rp.name:>28s}  {arr.shape}\n"
                                "All region TIFF/PNG for the same dataset+channel+axis must share the same HxW."
                            )
                        base = np.maximum(base, arr)
                composites[ax][cidx][ds_id] = base

            # NEW (per-region): also store each region individually (max over its files, if >1)
            for ax, regions_dict in by_axis_region.items():
                for region, paths in regions_dict.items():
                    reg_img = None
                    reg_shape = None
                    reg_ref = None
                    for rp in sorted(paths):
                        arr = read_gray(rp).astype(np.float32)
                        if ax in ("yz", "xz"):
                            arr = rotate_cw(arr)
                        if reg_img is None:
                            reg_img = arr
                            reg_shape = arr.shape
                            reg_ref = rp.name
                        else:
                            if arr.shape != reg_shape:
                                ds_name = name_by_id.get(ds_id, ds_id)
                                ch_name = channels[cidx]
                                raise SystemExit(
                                    "[assemble] Shape mismatch inside region while combining pieces.\n"
                                    f"  dataset={ds_name}  channel={ch_name}  axis={ax}  region={region}\n"
                                    f"  reference: {reg_ref:>28s}  {reg_shape}\n"
                                    f"  offending: {rp.name:>28s}  {arr.shape}\n"
                                )
                            reg_img = np.maximum(reg_img, arr)
                    region_composites[ax][cidx][region][ds_id] = reg_img

        # Build overlays once per axis (independent of channel)
        for ax in AXES:
            if borders_rgba[ax] is None or labels_rgba[ax] is None:
                bfiles = [p for p in all_imgs
                          if ax in p.stem.lower()
                          and any(k in p.stem.lower() for k in border_keys)]
                if bfiles:
                    # outlines (union)
                    brgba = load_union_border_with_alpha(bfiles)
                    if ax in ("yz", "xz"):
                        brgba = np.rot90(brgba, -1)
                    borders_rgba[ax] = brgba

                    # label positions: centroid per border file AFTER rotation
                    pts = []
                    H_W_ref = None
                    structure8 = np.ones((3, 3), dtype=bool)  # 8-connectivity

                    for bf in sorted(bfiles):
                        region = bf.stem.split("_")[0]
                        arr = read_gray(bf).astype(np.float32)
                        if ax in ("yz", "xz"):
                            arr = rotate_cw(arr)

                        H_W_ref = arr.shape if H_W_ref is None else H_W_ref

                        bw = (arr > 0)
                        labeled, n = cc_label(bw, structure=structure8)
                        if n == 0:
                            continue

                        centers = center_of_mass(bw, labeled, index=list(range(1, n + 1)))
                        for idx, (cy, cx) in enumerate(centers, start=1):
                            x = float(np.clip(cx, 0, H_W_ref[1] - 1))
                            y = float(np.clip(cy, 0, H_W_ref[0] - 1))
                            pts.append((x, y, region))

                    if pts and labels_rgba[ax] is None:
                        labels_rgba[ax] = make_labels_rgba(H_W_ref, pts,
                                                           rel_size=args.label_rel_size)

    # ---------- 2) per-(axis,channel) global normalization across datasets ----------
    norms = {}  # (ax,cidx) -> (lo,hi)
    for ax in AXES:
        for cidx in range(len(channels)):
            imgs = list(composites[ax][cidx].values())
            if not imgs:
                continue
            flat = np.concatenate([a.ravel() for a in imgs], axis=0).astype(np.float32)
            lo, hi = np.percentile(flat, [0.1, 99.9])
            norms[(ax,cidx)] = (float(lo), float(hi))
            print(f"[norm] {ax.upper()}  channel {cidx} ({channels[cidx]}): lo={lo:.2f} hi={hi:.2f}")

    # ---------- 3) sanity: across datasets, shapes must match for same (axis,channel) ----------
    for ax in AXES:
        for cidx in range(len(channels)):
            imgs = composites[ax][cidx]
            if not imgs:
                continue
            shapes = {(ds_id, arr.shape) for ds_id, arr in imgs.items()}
            if len({sh for _, sh in shapes}) > 1:
                lines = [f"[assemble] Shape mismatch across datasets for axis={ax} channel={channels[cidx]}:"]
                for ds_id, shp in sorted(shapes):
                    lines.append(f"  - {name_by_id.get(ds_id, ds_id):10s}  {shp}")
                lines.append("All dataset composites for the same axis+channel must share the same HxW.")
                raise SystemExit("\n")
    # ---------- 4) write per-dataset panels (per axis) ----------
    for ax in AXES:
        plane = plane_by_slice.get(ax, ax)
        out_panels = (out_panels_root)
        out_panels.mkdir(parents=True, exist_ok=True)
        for cidx in range(len(channels)):
            if (ax,cidx) not in norms:
                continue
            lo, hi = norms[(ax,cidx)]
            for ds_id, img in composites[ax][cidx].items():
                nd  = normalize_global(img, lo, hi)  # 0..1
                rgb = (nd * 255.0).astype(np.uint8)
                rgb = np.repeat(rgb[..., None], 3, axis=-1)
                rgb = alpha_over(rgb, borders_rgba[ax])  # outlines
                rgb = alpha_over(rgb, labels_rgba[ax])   # labels

                ds_name = name_by_id[ds_id]
                ch_slug = slugify(channels[cidx])
                iio.imwrite(out_panels / f"{ds_name}_{plane}_{ch_slug}.png", rgb)

    # ---------- 5) pairwise comparisons per (axis,channel) ----------
    for ax in AXES:
        plane = plane_by_slice.get(ax, ax)
        out_comps = (out_comps_root)
        out_comps.mkdir(parents=True, exist_ok=True)
        for cidx in range(len(channels)):
            if (ax,cidx) not in norms:
                continue

            # normalized panels for colorizing
            norm_panels = {}
            for ds_id, img in composites[ax][cidx].items():
                lo, hi = norms[(ax,cidx)]
                norm_panels[name_by_id[ds_id]] = normalize_global(img, lo, hi)

            ds_names_present = sorted(norm_panels.keys())
            for n1, n2 in combinations(ds_names_present, 2):
                col1 = colorize(norm_panels[n1], color_by_name.get(n1, "green"))
                col2 = colorize(norm_panels[n2], color_by_name.get(n2, "magenta"))
                blended = screen_blend(col1, col2)
                blended = alpha_over(blended, borders_rgba[ax])  # outlines
                blended = alpha_over(blended, labels_rgba[ax])   # labels

                blended = draw_titles(
                    blended,
                    left_text=n1, right_text=n2,
                    left_color=color_by_name.get(n1, "green"),
                    right_color=color_by_name.get(n2, "magenta"),
                    pad=12,
                    rel_size=args.title_rel_size
                )

                ch_slug = slugify(channels[cidx])
                iio.imwrite(out_comps / f"{n1}_{n2}_{plane}_{ch_slug}.png", blended)

    # ---------- 6) NEW: pairwise comparisons per REGION (axis,channel,region) ----------
    for ax in AXES:
        plane = plane_by_slice.get(ax, ax)
        for cidx in range(len(channels)):
            if (ax,cidx) not in norms:
                continue
            lo, hi = norms[(ax,cidx)]

            # Collect union of regions for this (ax,cidx)
            regions = sorted(region_composites[ax][cidx].keys())
            if not regions:
                continue

            for region in regions:
                # Build normalized per-dataset panels restricted to this region
                per_ds_norm = {}
                for ds_id, reg_img in region_composites[ax][cidx][region].items():
                    nd = normalize_global(reg_img, lo, hi)
                    per_ds_norm[name_by_id[ds_id]] = nd

                ds_names_present = sorted(per_ds_norm.keys())
                if len(ds_names_present) < 2:
                    print(f"[info] region '{region}' on {ax} c{cidx} has <2 datasets; skipping comparisons.")
                    continue

                for n1, n2 in combinations(ds_names_present, 2):
                    col1 = colorize(per_ds_norm[n1], color_by_name.get(n1, "green"))
                    col2 = colorize(per_ds_norm[n2], color_by_name.get(n2, "magenta"))
                    blended = screen_blend(col1, col2)
                    # Keep ALL borders/labels for orientation (not only the target region)
                    blended = alpha_over(blended, borders_rgba[ax])
                    blended = alpha_over(blended, labels_rgba[ax])

                    blended = draw_titles(
                        blended,
                        left_text=f"{n1}",
                        right_text=f"{n2}",
                        left_color=color_by_name.get(n1, "green"),
                        right_color=color_by_name.get(n2, "magenta"),
                        pad=12,
                        rel_size=args.title_rel_size
                    )

                    ch_slug = slugify(channels[cidx])
                    reg_slug = slugify(region)
                    out_path = out_comps_region_root / f"{reg_slug}__{n1}_{n2}_{plane}_{ch_slug}.png"
                    iio.imwrite(out_path, blended)

    print(f"Done.\n  Panels                -> {out_panels_root}\n  Comparisons           -> {out_comps_root}\n  Per-region comparisons-> {out_comps_region_root}")

if __name__ == "__main__":
    main()

