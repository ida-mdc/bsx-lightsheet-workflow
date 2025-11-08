#!/usr/bin/env python3
import argparse
import zarr
import numpy as np
import imageio.v3 as iio
import matplotlib
matplotlib.use("Agg")  # No GUI
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import csv

from skimage.segmentation import find_boundaries
from scipy.ndimage import center_of_mass, binary_dilation

# -------------------- helpers --------------------

def load_lazy_volume(zarr_path, channel=0):
    """Opens a Zarr store and returns the lazy array."""
    # This function is unchanged
    zroot = zarr.open(zarr_path, mode="r")
    arr = None
    if "0" in zroot:
        arr = zroot["0"]
    elif hasattr(zroot, "values"):
        for v in zroot.values():
            if isinstance(v, zarr.core.Array):
                arr = v
                break
    else:
        arr = zroot
    
    if arr is None:
        raise RuntimeError("Could not locate array in Zarr store.")
    
    if arr.ndim == 3: return arr
    if arr.ndim == 4:
        if arr.shape[0] < arr.shape[1] and arr.shape[0] < arr.shape[2]:
            print(f"  Assuming 4D shape (C,Z,Y,X). Selecting channel {channel} from {arr.shape[0]} channels.")
            if channel >= arr.shape[0]: raise IndexError(f"Channel index {channel} out of range for C dim (shape {arr.shape[0]})")
            return arr[channel]
        elif arr.shape[1] < arr.shape[0] and arr.shape[1] < arr.shape[2]:
            print(f"  Assuming 4D shape (Z,C,Y,X). Selecting channel {channel} from {arr.shape[1]} channels.")
            if channel >= arr.shape[1]: raise IndexError(f"Channel index {channel} out of range for C dim (shape {arr.shape[1]})")
            return arr[:, channel]
        else:
            print(f"  Warning: Ambiguous 4D shape. Assuming (C,Z,Y,X). Selecting channel {channel}.")
            if channel >= arr.shape[0]: raise IndexError(f"Channel index {channel} out of range for C dim (shape {arr.shape[0]})")
            return arr[channel]
    if arr.ndim == 5:
        print(f"  Assuming 5D shape (T,C,Z,Y,X). Selecting T=0, C={channel}.")
        if arr.shape[0] > 1: print(f"  Warning: Data has {arr.shape[0]} timepoints. Defaulting to T=0.")
        if channel >= arr.shape[1]: raise IndexError(f"Channel index {channel} out of range for C dim (shape {arr.shape[1]})")
        return arr[0, channel]
    raise RuntimeError(f"Unexpected array shape {arr.shape}.")


def rescale_slice_u8(a, vmin=None, vmax=None, pct=(1, 99)):
    """Rescales a 2D slice to 8-bit for visualization."""
    # This function is unchanged
    a = np.asarray(a, dtype=np.float32)
    if a.size == 0: return np.zeros(a.shape, dtype=np.uint8)
    if vmin is None or vmax is None:
        try:
            non_zero_pixels = a[a > 0]
            if non_zero_pixels.size == 0: lo, hi = 0, 1
            else: lo, hi = np.percentile(non_zero_pixels, pct)
        except IndexError: lo, hi = 0, 1
    else: lo, hi = float(vmin), float(vmax)
    hi = max(hi, lo + 1e-6)
    a = np.clip((a - lo) / (hi - lo), 0, 1)
    return (a * 255).astype(np.uint8)

def draw_frame(bg_u8, annotation_slice, id_to_name_map, id_to_parent_map,
               dpi=150, text_size=8, draw_labels=True, 
               border_thickness=3):
    """
    Renders a single frame with data, boundaries, and labels.
    Assumes bg_u8 and annotation_slice are the SAME shape.
    """
    H, W = bg_u8.shape

    fig_w = W / dpi
    fig_h = H / dpi
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    
    # 1. Draw high-res background
    ax.imshow(bg_u8, cmap="gray", interpolation="nearest")
    
    # 2. Create HASHED-COLOR boundaries
    boundaries_sharp = find_boundaries(annotation_slice, mode='inner', background=0)
    boundaries_thick = binary_dilation(boundaries_sharp, 
                                       iterations=border_thickness)
    
    boundary_values = np.zeros_like(annotation_slice)
    boundary_values[boundaries_thick] = annotation_slice[boundaries_thick]
    
    coloring_boundary_values = np.zeros_like(boundary_values)
    mask = boundary_values > 0
    symmetric_ids = boundary_values[mask] % 10000
    A_mod_C = symmetric_ids % 256
    
    # 2. Get our "hash prime" modulo 256 (this is just 155)
    B_mod_C = 279410275 % 256 
    
    # 3. Multiply them. The largest value is 255*155 = 39,525, which
    #    fits perfectly in a uint16 (max 65,535).
    #    Then we take the final modulo.
    hashed_ids = (A_mod_C * B_mod_C) % 256
    coloring_boundary_values[mask] = hashed_ids + 1
    
    boundary_mask = np.ma.masked_where(coloring_boundary_values == 0, 
                                     coloring_boundary_values)
    
    cmap = plt.get_cmap('hsv', 256) 
    cmap.set_bad(color='none')
    ax.imshow(boundary_mask, cmap=cmap, interpolation='nearest', 
              alpha=1.0, vmin=1, vmax=256) 

    # 3. Draw Labels
    if draw_labels:
        x_margin = W * 0.05
        y_margin = H * 0.05

        unique_ids = np.unique(annotation_slice)
        if unique_ids.size == 0:
             unique_ids = set()
        else:
             unique_ids = set(unique_ids) # Use a set for fast lookups

        # --- RE-ADDED: Build a set of parent IDs to suppress ---
        parent_ids_to_suppress = set()
        for region_id in unique_ids:
            if region_id == 0: continue
            # Get the parent of this region
            parent_id = id_to_parent_map.get(region_id)
            
            # If this region's parent is ALSO in the slice, add it to the suppress list
            if parent_id in unique_ids:
                parent_ids_to_suppress.add(parent_id)
        # --- End Re-added Block ---

        for region_id in unique_ids:
            if region_id == 0: continue
            
            # --- RE-ADDED: Check if this region is a suppressed parent ---
            if region_id in parent_ids_to_suppress:
                continue # Skip drawing this label
            # --- End Re-added Block ---
                
            try:
                y, x = center_of_mass(annotation_slice == region_id)
                name = id_to_name_map.get(region_id, "???")
                
                # Check if the text center is safely *within* the margins
                if x >= x_margin and x < (W - x_margin) and y >= y_margin and y < (H - y_margin):
                    ax.text(x, y, name, color='white', ha='center', va='center',
                            fontsize=text_size, bbox=dict(facecolor='black', alpha=0.8, pad=0.1))
                
            except Exception: 
                pass 
                
    ax.set_axis_off()
    fig.tight_layout(pad=0)
    fig.canvas.draw()
    
    w, h = fig.canvas.get_width_height()
    img = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8).reshape(h, w, 4)
    plt.close(fig)
    return img[:, :, 1:] # Return RGB, slicing off Alpha

# -------------------- main --------------------

def main():
    ap = argparse.ArgumentParser(description="Render video frames from a Zarr file and a matching atlas Zarr.")
    
    # ... (all arguments are the same) ...
    ap.add_argument("--zarr", required=True, help="Path or URL to the high-res OME-Zarr.")
    ap.add_argument("--atlas-zarr", required=True, help="Path or URL to the matching cropped atlas Zarr.")
    ap.add_argument("--csv", required=True, help="Path to the atlas CSV for name lookups.")
    ap.add_argument("--outdir", default="frames_out", help="Output directory for PNGs.")
    ap.add_argument("--channel", type=int, default=0, help="Channel index to render (for 4D/5D data).")
    ap.add_argument("--y-flip", action="store_true", help="Flip Y-axis of annotations to match data.")
    ap.add_argument("--z-flip", action="store_true", help="Flip Z-axis of annotations to match data.")
    ap.add_argument("--fps", type=int, default=12, help="Video framerate.")
    ap.add_argument("--text-size", type=int, default=8, help="Font size for labels.")
    ap.add_argument("--border-thickness", type=int, default=3, help="Thickness of border lines in pixels (e.g., 2 or 3).")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--vmin", type=float, default=None, help="Fixed low intensity.")
    ap.add_argument("--vmax", type=float, default=None, help="Fixed high intensity.")
    
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    # --- NEW: Load Name Map AND Parent Map from CSV ---
    id_to_acronym_map = {}
    id_to_parent_map = {} # <-- New map
    print(f"Loading CSV from {args.csv}...")
    try:
        with open(args.csv, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for i, row in enumerate(reader):
                if not row or row[0].strip().startswith('#'): continue
                try:
                    # Based on your image: ID=col 0, Acronym=col 2, ParentID=col 3
                    label_id = int(row[0])
                    acronym = row[2].strip()
                    parent_id = int(row[3]) # <-- Get parent ID
                    
                    id_to_acronym_map[label_id] = acronym
                    id_to_parent_map[label_id] = parent_id # <-- Store parent ID
                    
                except (ValueError, IndexError):
                    print(f"  Warning: Skipping malformed CSV row {i+1}: {row}")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        print("Please ensure format is ID,Name,Acronym,ParentID,...")
        return

    id_to_acronym_map[0] = 'background'
    print(f"  Loaded {len(id_to_acronym_map)} region names and parent maps.")
    # --- End New Block ---

    # 2. Load high-res data (LAZY)
    print(f"Opening lazy Zarr store: {args.zarr}")
    vol = load_lazy_volume(args.zarr, channel=args.channel)
    Z_data, Y_data, X_data = vol.shape
    print(f"Lazy data volume shape: {vol.shape}")

    # 3. Load atlas (LAZY)
    print(f"Opening lazy atlas Zarr: {args.atlas_zarr}")
    atlas_vol = load_lazy_volume(args.atlas_zarr, channel=0)
    Z_atlas, Y_atlas, X_atlas = atlas_vol.shape
    print(f"Lazy atlas volume shape: {atlas_vol.shape}")
    
    # 4. Check shapes
    if (Z_data, Y_data, X_data) != (Z_atlas, Y_atlas, X_atlas):
        print("--- WARNING ---")
        print(f"  Data shape ({Z_data},{Y_data},{X_data}) does not match atlas shape ({Z_atlas},{Y_atlas},{X_atlas}).")
        print("  This script assumes they are identical. Continuing, but results may be wrong.")
        print("---------------")
        Z_to_loop = Z_data
    else:
        print("  Data and atlas shapes match. Proceeding.")
        Z_to_loop = Z_data

    # 5. Render frames
    print("Rendering frames...")
    
    if args.z_flip:
        print("  Flipping Z-axis.")
        z_map = np.arange(Z_to_loop - 1, -1, -1)
    else:
        z_map = np.arange(Z_to_loop)
    
    if args.y_flip:
        print("  Flipping Y-axis.")

    for z_idx in range(Z_to_loop):
        slc_hires = np.asarray(vol[z_idx])
        bg_u8 = rescale_slice_u8(slc_hires, vmin=args.vmin, vmax=args.vmax)
        
        z_atlas_idx = z_map[z_idx]
        annotation_slice = np.asarray(atlas_vol[z_atlas_idx])
        
        if args.y_flip:
            annotation_slice = annotation_slice[::-1, :]
        
        # --- MODIFIED: Pass new map to draw_frame ---
        rgb = draw_frame(bg_u8, annotation_slice, id_to_acronym_map, id_to_parent_map,
                         dpi=args.dpi, text_size=args.text_size, draw_labels=True,
                         border_thickness=args.border_thickness)
        
        iio.imwrite(outdir / f"slice_{z_idx:04d}.png", rgb)
        
        if (z_idx % 20) == 0:
            print(f"  ... wrote slice {z_idx}/{Z_to_loop-1}")

    print(f"Done. PNGs are in: {outdir}")
    print("Tip: assemble a video with:")
    print(f"  ffmpeg -y -framerate {args.fps} -i {outdir}/slice_%04d.png -c:v libx264 -pix_fmt yuv420p slicing.mp4")

if __name__ == "__main__":
    main()
