#!/usr/bin/env python3
import zarr
from collections import defaultdict
import dask.array as da
import dask
import numpy as np
import os
import click
import imageio.v3 as iio
from dask.diagnostics import ProgressBar
import json
import csv
import matplotlib
matplotlib.use("Agg")  # No GUI
# import matplotlib.pyplot as plt # DO NOT USE PYPLOT
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image
from pathlib import Path

from skimage.segmentation import find_boundaries
from scipy.ndimage import center_of_mass, binary_dilation, label
import gc # For garbage collection

# --- --- --- --- --- --- --- --- --- --- --- ---
# ---         HELPER FUNCTIONS          ---
# --- --- --- --- --- --- --- --- --- --- --- ---

def get_label_ids(label_acronyms, acronym_to_id, id_to_path):
    """
    Expand one or more acronyms (e.g. 'HY', 'DMH') to the set of structure IDs
    for those regions *and all their descendants*, based on structure_id_path.
    """
    all_ids = set()
    # normalize paths to a "/<id>/" form for safe substring checks
    normalized = {sid: (f"/{sid}/" if not p.startswith("/") else p) 
                    for sid, p in id_to_path.items()}

    for ac in label_acronyms:
        sid = acronym_to_id.get(ac)
        if sid is None:
            print(f"Warning: acronym '{ac}' not found in CSV; skipping.")
            continue
        token = f"/{sid}/"
        # include the node itself and all descendants whose path contains /sid/
        for child_sid, path in normalized.items():
            if token in path:
                all_ids.add(child_sid)
    return sorted(all_ids)

def find_bounding_box(labels_data_dask, label_ids_for_bbox):
    """
    Finds the 3D bounding box for a list of label IDs, using the
    'mask.any()' method (which was found to be memory-efficient).
    """
    print("Finding bounding box (using 'mask.any()' method)...")
    if not label_ids_for_bbox:
        print("Error: No label IDs provided for bounding box.")
        return None

    mask = da.isin(labels_data_dask, label_ids_for_bbox)
    print("Defining lazy 1D axis projections...")
    z_any = mask.any(axis=(1, 2))
    y_any = mask.any(axis=(0, 2))
    x_any = mask.any(axis=(0, 1))

    z_min_task = da.where(z_any)[0].min()
    z_max_task = da.where(z_any)[0].max()
    y_min_task = da.where(y_any)[0].min()
    y_max_task = da.where(y_any)[0].max()
    x_min_task = da.where(x_any)[0].min()
    x_max_task = da.where(x_any)[0].max()

    try:
        print("Computing min/max bounds (this is the heavy step)...")
        with ProgressBar():
            z_min_val, z_max_val, y_min_val, y_max_val, x_min_val, x_max_val = dask.compute(
                z_min_task, z_max_task, y_min_task, y_max_task, x_min_task, x_max_task
            )
    
    except ValueError as e:
        if "zero-size array" in str(e):
            print(f"Warning: No pixels found for crop region labels. Cannot proceed.")
            return None
        else:
            raise e

    z_slice = slice(int(z_min_val), int(z_max_val) + 1)
    y_slice = slice(int(y_min_val), int(y_max_val) + 1)
    x_slice = slice(int(x_min_val), int(x_max_val) + 1)
    
    print(f"BBox found: Z={z_slice}, Y={y_slice}, X={x_slice}")
    return (z_slice, y_slice, x_slice)

@dask.delayed
def process_and_save_batch(batch_of_slices, id_to_name_map, id_to_parent_map,
                           dpi, text_size, border_thickness, min_region_size,
                           lbl_dir, prefix, plane_name_lower, slice_dim_name,
                           ids_with_children,
                           id_to_path, min_draw_level,
                           rotate_cw,
                           focus_ids_set):
    """
    Dask-delayed worker. Renders/saves each slice in the batch.
    Only the imagery/borders are rotated for X/Y views; labels remain upright.
    """
    try:
        for global_slice_index, slice_data_numpy in batch_of_slices:
            if slice_data_numpy.max() == 0:
                continue

            # NOTE: Do NOT rotate the raw slice here. We rotate only the boundary masks
            # inside draw_frame so text stays upright.
            rgb_frame = draw_frame(
                annotation_slice=slice_data_numpy,
                id_to_name_map=id_to_name_map,
                id_to_parent_map=id_to_parent_map,
                dpi=dpi,
                text_size=text_size,
                border_thickness=border_thickness,
                min_region_size=min_region_size,
                ids_with_children=ids_with_children,
                id_to_path=id_to_path,
                min_draw_level=min_draw_level,
                focus_ids_set=focus_ids_set,
                rotate_cw=rotate_cw  # <--- NEW: pass rotation intent
            )

            filename_lbl = f"{prefix}_labels_{plane_name_lower}_{slice_dim_name}{global_slice_index:04d}.png"
            iio.imwrite(f"{lbl_dir}/{filename_lbl}", rgb_frame)
            del rgb_frame

        return len(batch_of_slices)
    except Exception as e:
        print(f"Error processing batch: {e}")
        return None


def draw_frame(annotation_slice, id_to_name_map, id_to_parent_map,
               dpi=150, text_size=8, draw_labels=True,
               border_thickness=3, min_region_size=50,
               ids_with_children=None,
               id_to_path=None, min_draw_level=0,
               focus_ids_set=None,
               rotate_cw=False):
    """
    Renders a single frame on a black background.
    For X/Y axes we rotate ONLY the boundary masks by 90° CW.
    Label text stays upright; only its *position* is mapped to the rotated canvas.
    """
    H, W = annotation_slice.shape

    # Output canvas size depends on whether we rotate the imagery
    outH, outW = (W, H) if rotate_cw else (H, W)

    # Helpers -----------------------------------------------------------
    def rot90_cw_mask(m):
        return np.rot90(m, -1) if rotate_cw else m

    def map_point(y, x):
        # Map original (y,x) to rotated canvas coordinates
        # For CW: (y, x) -> (y' = x, x' = H - 1 - y); else unchanged
        if rotate_cw:
            return (x, H - 1 - y)
        else:
            return (y, x)
    # -------------------------------------------------------------------

    # Background
    bg_u8 = np.zeros((outH, outW), dtype=np.uint8)

    fig_w = outW / dpi
    fig_h = outH / dpi

    fig = Figure(figsize=(fig_w, fig_h), dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])

    # Draw black background
    ax.imshow(bg_u8, cmap="gray", interpolation="nearest")

    # --- Boundaries (computed on original, then rotated if needed) -----
    boundaries_sharp = find_boundaries(annotation_slice, mode='inner', background=0)
    boundaries_thick = binary_dilation(boundaries_sharp, iterations=border_thickness)

    if focus_ids_set is None:
        focus_ids_set = set()

    in_focus_raw  = boundaries_thick & np.isin(annotation_slice, list(focus_ids_set))
    out_focus_raw = boundaries_thick & (~np.isin(annotation_slice, list(focus_ids_set))) & (annotation_slice > 0)

    # Rotate masks (imagery only)
    in_focus  = rot90_cw_mask(in_focus_raw)
    out_focus = rot90_cw_mask(out_focus_raw)

    # Draw out-of-focus boundaries (light gray via alpha)
    out_img = np.ma.masked_where(~out_focus, np.ones((outH, outW), dtype=float))
    ax.imshow(out_img, cmap='gray', vmin=0, vmax=1, interpolation='nearest', alpha=1.0)

    # Draw in-focus boundaries (white)
    in_img = np.ma.masked_where(~in_focus, np.ones((outH, outW), dtype=float))
    ax.imshow(in_img, cmap='gray', vmin=0, vmax=1, interpolation='nearest', alpha=1.0)

    # --- Labels (never rotate text; only map positions) ----------------
    if draw_labels:
        x_margin = outW * 0.05
        y_margin = outH * 0.05

        unique_ids = np.unique(annotation_slice)
        unique_ids = set(unique_ids) if unique_ids.size else set()

        # Suppress parents when child present
        parent_ids_to_suppress = set()
        for region_id in unique_ids:
            if region_id == 0:
                continue
            parent_id = id_to_parent_map.get(region_id)
            if parent_id in unique_ids:
                parent_ids_to_suppress.add(parent_id)

        for region_id in unique_ids:
            if region_id == 0:
                continue
#            if region_id not in focus_ids_set:
#                continue

            if id_to_path:
                path_str = id_to_path.get(region_id, "/")
                level = path_str.strip('/').count('/')
                if level < min_draw_level:
                    continue

            if region_id in parent_ids_to_suppress:
                continue

            base_name = id_to_name_map.get(region_id, "")
            name = base_name[:-2] if base_name.endswith(("-L", "-R")) else base_name

            region_mask = (annotation_slice == region_id)
            labeled_components, num_features = label(region_mask)
            if num_features == 0:
                continue

            for comp_label in range(1, num_features + 1):
                try:
                    component_mask = (labeled_components == comp_label)
                    size = np.count_nonzero(component_mask)
                    if size < min_region_size:
                        continue

                    y, x = center_of_mass(component_mask)  # in original coords
                    if np.isnan(y) or np.isnan(x):
                        continue

                    # Map to rotated canvas coords (if any)
                    y_m, x_m = map_point(y, x)

                    # Keep inside margins of the *output* canvas
                    if (x_m >= x_margin and x_m < (outW - x_margin) and
                        y_m >= y_margin and y_m < (outH - y_margin)):
                        ax.text(
                            x_m, y_m, name,
                            color='white', ha='center', va='center',
                            fontsize=text_size,
                            rotation=0,  # <- NEVER rotate text
                            bbox=dict(facecolor='black', alpha=0.8, pad=0.1)
                        )
                except Exception:
                    pass

    ax.set_axis_off()
    canvas.draw()
    w, h = canvas.get_width_height()
    img = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    return img[:, :, :3]



def save_border_slices(cropped_labels_dask, output_dir, prefix, axis,
                       id_to_name_map, id_to_parent_map, dpi, text_size, border_thickness,
                       min_region_size, batch_size, ids_with_children,
                       id_to_path, min_draw_level, focus_ids_set):
    """
    Slices a 3D Dask array along a specified axis, reading in one "chunk-slab"
    at a time and parallelizing the rendering/saving of slices within that slab
    in batches.
    """
    
    print(f"Slicing (in parallel slabs/batches) along axis: {axis}")
    Z, Y, X = cropped_labels_dask.shape
    
    # --- Define slicing parameters based on axis ---
    if axis == 'Z':
        num_slices = Z
        plane_name = "XY"
        slice_dim_name = "z"
        slab_size = cropped_labels_dask.chunksize[0] 
        dim_to_loop = Z
    elif axis == 'Y':
        num_slices = Y
        plane_name = "XZ"
        slice_dim_name = "y"
        slab_size = cropped_labels_dask.chunksize[1]
        dim_to_loop = Y
    elif axis == 'X':
        num_slices = X
        plane_name = "ZY"
        slice_dim_name = "x"
        slab_size = cropped_labels_dask.chunksize[2]
        dim_to_loop = X
    else:
        raise ValueError(f"Invalid axis: {axis}")

    rotate_cw = axis in ('X', 'Y')

    lbl_dir = f"{output_dir}/{prefix}_labels_{plane_name}"
    os.makedirs(lbl_dir, exist_ok=True)
    print(f"Saving {num_slices} {plane_name} slices to {lbl_dir} (in {slab_size}-slice slabs, {batch_size}-slice batches)")

    # --- SLAB-BY-SLAB LOOP ---
    global_slice_count = 0
    for start_idx in range(0, dim_to_loop, slab_size):
        end_idx = min(start_idx + slab_size, dim_to_loop)
        num_slices_in_slab = end_idx - start_idx
        
        print(f"\n--- Processing slab: {slice_dim_name}={start_idx} to {end_idx-1} ---")
        
        # 1. Build the lazy slab (3D)
        print("  1. Defining lazy slab...")
        if axis == 'Z':
            lazy_slab = cropped_labels_dask[start_idx:end_idx, :, :]
        elif axis == 'Y':
            lazy_slab = cropped_labels_dask[:, start_idx:end_idx, :]
        elif axis == 'X':
            lazy_slab = cropped_labels_dask[:, :, start_idx:end_idx]

        # 2. Compute the ENTIRE slab into RAM
        print(f"  2. Loading {num_slices_in_slab} slices into RAM (I/O step)...")
        with ProgressBar():
            slab_in_ram = lazy_slab.compute()
        print("      ...Slab loaded.")

        # 3. Build parallel BATCH tasks for this slab
        print(f"  3. Building parallel save tasks for {num_slices_in_slab} slices in batches of {batch_size}...")
        
        all_tasks = []
        current_batch = [] # List of (index, numpy_slice) tuples

        for i_in_slab in range(num_slices_in_slab):
            global_slice_index = start_idx + i_in_slab
            
            # This is a fast numpy slice from RAM
            if axis == 'Z':
                slice_data_numpy = slab_in_ram[i_in_slab, :, :]
            elif axis == 'Y':
                slice_data_numpy = slab_in_ram[:, i_in_slab, :]
            elif axis == 'X':
                slice_data_numpy = slab_in_ram[:, :, i_in_slab]

            # Add to batch. We MUST copy the array to break the reference to the
            # 6GB slab_in_ram, preventing the memory leak.
            current_batch.append( (global_slice_index, np.array(slice_data_numpy)) )

            # If batch is full, create a task and clear the batch
            if len(current_batch) == batch_size:
                task = process_and_save_batch(
                    current_batch, id_to_name_map, id_to_parent_map,
                    dpi, text_size, border_thickness, min_region_size,
                    lbl_dir, prefix, plane_name.lower(), slice_dim_name,
                    ids_with_children,
                    id_to_path, min_draw_level, rotate_cw, focus_ids_set
                )
                all_tasks.append(task)
                current_batch = [] # Start a new batch
        
        # Add the final partial batch if any slices are left
        if current_batch:
            task = process_and_save_batch(
                current_batch, id_to_name_map, id_to_parent_map,
                dpi, text_size, border_thickness, min_region_size,
                lbl_dir, prefix, plane_name.lower(), slice_dim_name,
                ids_with_children,
                id_to_path, min_draw_level, rotate_cw, focus_ids_set
            )
            all_tasks.append(task)

        # 4. Compute all batch tasks for this slab in parallel
        print(f"  4. Executing {len(all_tasks)} batch tasks in parallel...")
        with ProgressBar():
            dask.compute(all_tasks)
        
        # 5. Clear the slab from memory
        print(f"      ...Slab processing complete. Clearing slab from memory.")
        del slab_in_ram
        del all_tasks
        gc.collect()
        
        print(f"--- Slab {start_idx}-{end_idx-1} complete. ({global_slice_index+1} / {num_slices}) ---")

    print(f"\n--- Slicing Complete ---")
    print(f"Label border slices saved to: {lbl_dir}")
# --- --- --- --- --- --- --- --- --- --- --- ---
# ---         MAIN CLICK FUNCTION         ---
# --- --- --- --- --- --- --- --- --- --- --- ---

@click.command()
@click.option('--labels-path', 
              type=click.Path(exists=True, file_okay=False), 
              required=True, 
              help='Path to the labels OME-Zarr store.')
@click.option('--csv-path', 
              type=click.Path(exists=True, dir_okay=False), 
              required=True, 
              help='Path to the atlas CSV for name/parent lookups.')
@click.option('--output-dir', 
              type=click.Path(file_okay=False), 
              required=True, 
              help='Path to save output slice directories.')
@click.option('--crop-region', 
              required=True, 
              help='Comma-separated list of label names to use for the bounding box (e.g., "HY" or "TU,DMH").')
@click.option('--prefix', 
              help='Prefix for output subdirectories/filenames. Defaults to --crop-region value.')
@click.option('--axis', 
              type=click.Choice(['Z', 'Y', 'X'], case_sensitive=False), 
              default='Z', 
              help='Axis to slice along (Z, Y, or X).')
@click.option('--force-recompute', 
              is_flag=True, 
              default=False, 
              help='Force re-computation of the bounding box, ignoring any cache.')
@click.option('--cache-dir', 
              type=click.Path(file_okay=False), 
              default=None, 
              help='Shared directory to store/load bounding box cache files (e.g., .bbox_cache_HY.json).')
@click.option('--dpi', type=int, default=150, help="DPI for output PNGs.")
@click.option('--text-size', type=int, default=24, help="Font size for labels.")
@click.option('--border-thickness', type=int, default=2, help="Thickness of border lines in pixels.")
@click.option('--min-region-size', type=int, default=200, 
              help="Minimum pixel count to draw a region's name.",
              show_default=True)
@click.option('--batch-size', type=int, default=10, 
              help="Number of slices to process in each parallel batch.",
              show_default=True)
@click.option('--min-draw-level', type=int, default=2,  # <--- NEW
              help="Minimum structure level to draw labels for (e.g., 2 skips root and level 1).",
              show_default=True)
def main(labels_path, csv_path, output_dir, crop_region, prefix, axis, force_recompute, cache_dir,
         dpi, text_size, border_thickness, min_region_size, batch_size,
         min_draw_level): # <--- MODIFIED
    """
    Crops an OME-Zarr atlas to a bounding box, filters to that region's
    hierarchy, then saves 2D slices as PNGs with label borders and
    names rendered.
    """
    print(f"--- Starting Atlas Border Rendering ---")
    os.makedirs(output_dir, exist_ok=True)
    
    # --- 1. Load CSV Name/Parent Maps ---
    id_to_name_map = {}
    id_to_parent_map = {}
    acronym_to_id = {}
    id_to_path = {}
    print(f"Loading CSV from {csv_path}...")
    try:
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            # Find header to dynamically get columns
            header = next(reader)
            header = [h.strip().lower() for h in header]
            
            # Find required columns
            try:
                id_col = header.index("id")
                acronym_col = header.index("acronym")
                parent_col = header.index("parent_structure_id")
            except ValueError as e:
                print(f"Error: CSV missing required column. Found: {header}")
                print(f"Required: 'id', 'acronym', 'parent_structure_id'")
                return
            
            # Check for optional structure_id_path, needed for level filtering
            path_col = None
            if 'structure_id_path' in header:
                path_col = header.index('structure_id_path')
                print("  Found 'structure_id_path' column, enabling level-based filtering.")
            else:
                print("  Warning: 'structure_id_path' column not found in CSV. --min-draw-level will have no effect.")
                
            for i, row in enumerate(reader):
                if not row or row[0].strip().startswith('#'): continue
                try:
                    label_id = int(row[id_col])
                    acronym = row[acronym_col].strip()
                    parent_id_str = row[parent_col].strip()
                    
                    parent_id = int(parent_id_str) if parent_id_str not in ["", "0", "None", "null"] else 0
                    
                    id_to_name_map[label_id] = acronym
                    id_to_parent_map[label_id] = parent_id
                    acronym_to_id[acronym] = label_id

                    if path_col is not None:
                        id_to_path[label_id] = row[path_col].strip()
                    
                except (ValueError, IndexError):
                    print(f"  Warning: Skipping malformed CSV row {i+2}: {row}")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return

    id_to_name_map[0] = 'background'
    print(f"  Loaded {len(id_to_name_map)} region names and parent maps.")
    
    # Build "has children" set from the parent map
    children_of = defaultdict(set)
    for child_id, parent_id in id_to_parent_map.items():
        if parent_id and parent_id != 0:
            children_of[parent_id].add(child_id)

    ids_with_children = {pid for pid, kids in children_of.items() if len(kids) > 0}
    leaf_ids = (set(id_to_name_map.keys()) - ids_with_children) - {0}
    print(f"Leaf structures: {len(leaf_ids)} | Parents-with-children: {len(ids_with_children)}")

    # --- 2. Open Zarr Array ---
    try:
        labels_data_dask = da.from_zarr(f"{labels_path}/0")
        
        if labels_data_dask.ndim == 4:
            if labels_data_dask.shape[0] == 1:
                print(f"Detected 4D label data {labels_data_dask.shape}. Squeezing first dimension.")
                labels_data_dask = labels_data_dask[0] # Squeeze (1, Z, Y, X) -> (Z, Y, X)
            else:
                 raise ValueError(f"Label data has non-singleton 4D shape {labels_data_dask.shape}. Expected 3D (Z,Y,X) or 4D (1,Z,Y,X).")
        
        print(f"Label data (Z, Y, X) shape: {labels_data_dask.shape}")

    except Exception as e:
        print(f"Error opening Zarr store: {e}")
        return

    # --- 3. Get Label IDs for Cropping ---
    crop_region_names = [name.strip() for name in crop_region.split(',')]
    if not crop_region_names:
        print(f"Error: --crop-region was empty or invalid.")
        return
        
    if not id_to_path:
        print("Error: Cannot expand crop region. 'structure_id_path' column missing from CSV.")
        return
        
    crop_label_ids = get_label_ids(crop_region_names, acronym_to_id, id_to_path)
    print(f"Crop region '{crop_region}' maps to label IDs: {crop_label_ids[:50]}... (total {len(crop_label_ids)})")

    # --- 4. Find Bounding Box (with Caching) ---
    bbox_slices = None
    bbox_cache_data = {}

    if cache_dir:
        cache_base_path = cache_dir
        os.makedirs(cache_base_path, exist_ok=True)
    else:
        cache_base_path = output_dir

    cache_region_tag = "_".join(sorted(crop_region_names))
    cache_filename = f".bbox_cache_{cache_region_tag}.json"
    cache_path = os.path.join(cache_base_path, cache_filename)

    if os.path.exists(cache_path) and not force_recompute:
        print(f"Found bounding box cache, loading from: {cache_path}")
        try:
            with open(cache_path, 'r') as f:
                bbox_cache_data = json.load(f)
            z_slice = slice(*bbox_cache_data['z_slice'])
            y_slice = slice(*bbox_cache_data['y_slice'])
            x_slice = slice(*bbox_cache_data['x_slice'])
            bbox_slices = (z_slice, y_slice, x_slice)
            print(f"BBox loaded: Z={z_slice}, Y={y_slice}, X={x_slice}")
        except Exception as e:
            print(f"Warning: Could not load cache file. Recomputing. Error: {e}")
            bbox_slices = None
            bbox_cache_data = {}

    if bbox_slices is None:
        if force_recompute:
            print("Forcing bounding box re-computation...")
        else:
            print(f"No cache found at {cache_path}. Computing new bounding box...")
            
        bbox_slices = find_bounding_box(labels_data_dask, crop_label_ids)
        
        if bbox_slices:
            bbox_cache_data = {
                'z_slice': [bbox_slices[0].start, bbox_slices[0].stop],
                'y_slice': [bbox_slices[1].start, bbox_slices[1].stop],
                'x_slice': [bbox_slices[2].start, bbox_slices[2].stop]
            }
            print(f"Saving bounding box to cache: {cache_path}")
            with open(cache_path, 'w') as f:
                json.dump(bbox_cache_data, f, indent=2)

    if bbox_slices is None:
        print("Could not find or compute bounding box. Exiting.")
        return
        
    (z_slice, y_slice, x_slice) = bbox_slices

    # --- 5. Lazily Crop and Filter Data ---
    print("Applying lazy crop...")
    cropped_labels_dask = labels_data_dask[z_slice, y_slice, x_slice]

    # --- 6. Process and Save Slices ---
    output_prefix = prefix if prefix else cache_region_tag
    
    focus_ids_set = set(crop_label_ids)

    save_border_slices(
        cropped_labels_dask=cropped_labels_dask,
        output_dir=output_dir,
        prefix=output_prefix,
        axis=axis,
        id_to_name_map=id_to_name_map,
        id_to_parent_map=id_to_parent_map,
        dpi=dpi,
        text_size=text_size,
        border_thickness=border_thickness,
        min_region_size=min_region_size,
        batch_size=batch_size,
        ids_with_children=ids_with_children,
        id_to_path=id_to_path,
        min_draw_level=min_draw_level,
        focus_ids_set=focus_ids_set
    )

# --- --- --- --- --- --- --- --- --- --- --- ---
# ---     SCRIPT ENTRY POINT            ---
# --- --- --- --- --- --- --- --- --- --- --- ---

if __name__ == "__main__":
    main()
