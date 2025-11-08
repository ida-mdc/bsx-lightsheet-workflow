#!/usr/bin/env python3
import zarr
import dask.array as da
import dask
import numpy as np
import tifffile
import os
import click
import imageio.v3 as iio
from dask.diagnostics import ProgressBar
from skimage import exposure
from skimage.util import img_as_ubyte
import json
import csv
from collections import defaultdict
import gc

def _percentiles_from_histogram(counts, bin_edges, percentiles):
    """
    Calculates approximate percentiles from a pre-computed histogram.
    """
    print("... calculating percentiles from histogram...")
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    cum_counts = np.cumsum(counts)
    total_count = cum_counts[-1]
    
    p_values = []
    for p in percentiles:
        target_count = p / 100.0 * total_count
        idx = np.searchsorted(cum_counts, target_count)
        if idx >= len(bin_centers):
            idx = len(bin_centers) - 1
        p_values.append(bin_centers[idx])
    return p_values

@dask.delayed
def process_and_save_raw_batch(batch_of_slices, num_channels, file_format, 
                               normalization_ranges, raw_dirs, 
                               prefix, plane_name_lower, slice_dim_name,
                               rotate_cw):
    """
    A Dask-delayed "worker" function.
    It receives a BATCH of pre-computed numpy slices and sequentially
    saves their channels to disk.
    """
    try:
        # Sequential loop *within* the batch
        for global_slice_index, slice_data_numpy in batch_of_slices:
            for c in range(num_channels):
                raw_slice_chan = slice_data_numpy[c, :, :]
                if rotate_cw:
                    raw_slice_chan = np.rot90(raw_slice_chan, -1)
                
                filename_raw = f"{prefix}_raw_{plane_name_lower}_{slice_dim_name}{global_slice_index:04d}_c{c}.{file_format}"
                output_path = f"{raw_dirs[c]}/{filename_raw}"
                
                if file_format == 'tif':
                    tifffile.imwrite(output_path, raw_slice_chan, imagej=True)
                else: # 'png'
                    p_low_c, p_high_c = normalization_ranges[c]
                    if p_high_c <= p_low_c:
                        p_high_c = p_low_c + 1e-6
                    
                    raw_rescaled = exposure.rescale_intensity(raw_slice_chan, in_range=(p_low_c, p_high_c), out_range=(0, 1.0))
                    raw_u8 = img_as_ubyte(raw_rescaled)
                    iio.imwrite(output_path, raw_u8)
        
        return len(batch_of_slices)
    except Exception as e:
        print(f"Error processing batch: {e}")
        return None

# --- --- --- --- --- --- --- --- --- --- --- ---
# ---           HELPER FUNCTIONS            ---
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

    # 1. Define lazy mask
    mask = da.isin(labels_data_dask, label_ids_for_bbox)

    # 2. Define lazy 1D projections
    print("Defining lazy 1D axis projections...")
    z_any = mask.any(axis=(1, 2))  # (Z,) shape
    y_any = mask.any(axis=(0, 2))  # (Y,) shape
    x_any = mask.any(axis=(0, 1))  # (X,) shape

    # 3. Define lazy min/max computations on those 1D arrays
    z_min_task = da.where(z_any)[0].min()
    z_max_task = da.where(z_any)[0].max()
    y_min_task = da.where(y_any)[0].min()
    y_max_task = da.where(y_any)[0].max()
    x_min_task = da.where(x_any)[0].min()
    x_max_task = da.where(x_any)[0].max()

    try:
        # 4. Compute all 6 values in ONE call.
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

    # 5. Create slices
    z_slice = slice(int(z_min_val), int(z_max_val) + 1)
    y_slice = slice(int(y_min_val), int(y_max_val) + 1)
    x_slice = slice(int(x_min_val), int(x_max_val) + 1)
    
    print(f"BBox found: Z={z_slice}, Y={y_slice}, X={x_slice}")
    return (z_slice, y_slice, x_slice)


def save_slices(cropped_raw_dask, output_dir, prefix, axis, file_format, 
                normalization_ranges=None, batch_size=10):
    """
    Slices a Dask array along a specified axis, reading in one "chunk-slab"
    at a time and parallelizing the processing/saving of slices within that slab
    in batches.
    """
    
    print(f"Slicing (in parallel slabs/batches) along axis: {axis}")
    C, Z, Y, X = cropped_raw_dask.shape
    computed_norm_ranges = [] 

    # --- PNG Normalization (PER CHANNEL) ---
    if file_format == 'png':
        if normalization_ranges is not None and len(normalization_ranges) == C:
            print(f"Using cached PER-CHANNEL normalization ranges:")
            for c in range(C):
                print(f"  Channel {c}: [{normalization_ranges[c][0]:.2f}, {normalization_ranges[c][1]:.2f}]")
        else:
            if normalization_ranges is not None:
                print(f"Warning: Cached normalization has {len(normalization_ranges)} channels, but data has {C}. Recomputing.")
            
            print("Calculating PER-CHANNEL normalization ranges (Optimized)...")
            normalization_ranges = []
            
            # Pass 1: Get min/max
            print("... Pass 1/2: Computing min/max for all channels...")
            min_max_tasks = []
            for c in range(C):
                channel_data = cropped_raw_dask[c, ...]
                min_max_tasks.append(channel_data.min())
                min_max_tasks.append(channel_data.max())
            with ProgressBar():
                min_max_results = dask.compute(min_max_tasks)[0]
            min_max_pairs = list(zip(min_max_results[0::2], min_max_results[1::2]))

            # Pass 2: Get histograms
            print("... Pass 2/2: Computing histograms for all channels...")
            hist_tasks = []
            for c in range(C):
                channel_data = cropped_raw_dask[c, ...]
                min_val, max_val = min_max_pairs[c]
                if max_val <= min_val:
                    hist_tasks.append(None)
                else:
                    hist_tasks.append(da.histogram(
                        channel_data, bins=4096, range=[min_val, max_val]
                    ))
            with ProgressBar():
                hist_results = dask.compute(hist_tasks)[0]

            # Calculate percentiles from histograms
            for c in range(C):
                hist_data = hist_results[c]
                min_val, max_val = min_max_pairs[c]
                if hist_data is None:
                    print(f"... Channel {c} is empty or flat. Using range [{min_val}, {max_val+1e-6}].")
                    p_low_c, p_high_c = float(min_val), float(max_val + 1e-6)
                else:
                    hist_computed, edges_computed = hist_data
                    p_vals_computed = _percentiles_from_histogram(
                        hist_computed, edges_computed, [0.1, 99.9]
                    )
                    p_low_c, p_high_c = p_vals_computed[0], p_vals_computed[1]
                print(f"  Channel {c} range: [{p_low_c:.2f}, {p_high_c:.2f}]")
                normalization_ranges.append((p_low_c, p_high_c))
        
        computed_norm_ranges = normalization_ranges
    
    # --- Define slicing parameters based on axis ---
    if axis == 'Z':
        num_slices, plane_name, slice_dim_name, slab_size, dim_to_loop = Z, "XY", "z", cropped_raw_dask.chunksize[1], Z
    elif axis == 'Y':
        num_slices, plane_name, slice_dim_name, slab_size, dim_to_loop = Y, "XZ", "y", cropped_raw_dask.chunksize[2], Y
    elif axis == 'X':
        num_slices, plane_name, slice_dim_name, slab_size, dim_to_loop = X, "ZY", "x", cropped_raw_dask.chunksize[3], X
    else:
        raise ValueError(f"Invalid axis: {axis}")

    rotate_cw = axis in ('X', 'Y')

    print(f"Saving {num_slices} {plane_name} slices (in {slab_size}-slice slabs, {batch_size}-slice batches)")
    
    raw_dirs = []
    for c in range(C):
        raw_dir = f"{output_dir}/{prefix}_raw_{plane_name}_c{c}"
        os.makedirs(raw_dir, exist_ok=True)
        raw_dirs.append(raw_dir)
    print(f"Output directories: {raw_dirs[0]} ...")

    # --- SLAB-BY-SLAB LOOP ---
    global_slice_index = 0
    for start_idx in range(0, dim_to_loop, slab_size):
        end_idx = min(start_idx + slab_size, dim_to_loop)
        num_slices_in_slab = end_idx - start_idx
        
        print(f"\n--- Processing slab: {slice_dim_name}={start_idx} to {end_idx-1} ---")
        
        # 1. Build lazy slab
        print("  1. Defining lazy slab...")
        if axis == 'Z':
            lazy_slab = cropped_raw_dask[:, start_idx:end_idx, :, :]
        elif axis == 'Y':
            lazy_slab = cropped_raw_dask[:, :, start_idx:end_idx, :]
        elif axis == 'X':
            lazy_slab = cropped_raw_dask[:, :, :, start_idx:end_idx]

        # 2. Compute slab into RAM
        print(f"  2. Loading {num_slices_in_slab} slices into RAM (I/O step)...")
        with ProgressBar():
            slab_in_ram = lazy_slab.compute()
        print("     ...Slab loaded.")

        # 3. Build parallel BATCH tasks
        print(f"  3. Building parallel save tasks for {num_slices_in_slab} slices in batches of {batch_size}...")
        all_tasks = []
        current_batch = []

        for i_in_slab in range(num_slices_in_slab):
            global_slice_index = start_idx + i_in_slab
            
            # This is a fast numpy slice from RAM, copied to prevent memory leak
            if axis == 'Z':
                slice_data_numpy = np.array(slab_in_ram[:, i_in_slab, :, :])
            elif axis == 'Y':
                slice_data_numpy = np.array(slab_in_ram[:, :, i_in_slab, :])
            elif axis == 'X':
                slice_data_numpy = np.array(slab_in_ram[:, :, :, i_in_slab])
            
            current_batch.append( (global_slice_index, slice_data_numpy) )

            if len(current_batch) == batch_size:
                task = process_and_save_raw_batch(
                    current_batch, C, file_format,
                    normalization_ranges, raw_dirs, prefix,
                    plane_name.lower(), slice_dim_name, rotate_cw
                )
                all_tasks.append(task)
                current_batch = []
        
        if current_batch: # Add the final partial batch
            task = process_and_save_raw_batch(
                current_batch, C, file_format,
                normalization_ranges, raw_dirs, prefix,
                plane_name.lower(), slice_dim_name, rotate_cw
            )
            all_tasks.append(task)

        # 4. Compute all batch tasks in parallel
        print(f"  4. Executing {len(all_tasks)} batch tasks in parallel...")
        with ProgressBar():
            dask.compute(all_tasks)
        
        # 5. Clear memory
        print(f"     ...Slab processing complete. Clearing slab from memory.")
        del slab_in_ram
        del all_tasks
        del current_batch
        gc.collect()
        
        print(f"--- Slab {start_idx}-{end_idx-1} complete. ({global_slice_index+1} / {num_slices}) ---")

    print(f"\n--- Slicing Complete ---")
    
    if file_format == 'png':
        return computed_norm_ranges
    else:
        return None

# --- --- --- --- --- --- --- --- --- --- --- ---
# ---           MAIN CLICK FUNCTION         ---
# --- --- --- --- --- --- --- --- --- --- --- ---

@click.command()
@click.option('--raw-path', 
              type=click.Path(exists=True, file_okay=False), 
              required=True, 
              help='Path to the raw OME-Zarr store.')
@click.option('--labels-path', 
              type=click.Path(exists=True, file_okay=False), 
              required=True, 
              help='Path to the labels OME-Zarr store (for bounding box).')
@click.option('--csv-path', 
              type=click.Path(exists=True, dir_okay=False), 
              required=True, 
              help='Path to the atlas CSV for name/parent/path lookups.')
@click.option('--output-dir', 
              type=click.Path(file_okay=False), 
              required=True, 
              help='Path to save output slice directories.')
@click.option('--crop-region', 
              required=True, 
              help='Comma-separated list of label acronyms for the bounding box (e.g., "HY").')
@click.option('--prefix', 
              help='Prefix for output subdirectories/filenames. Defaults to --crop-region value.')
@click.option('--axis', 
              type=click.Choice(['Z', 'Y', 'X'], case_sensitive=False), 
              default='Z', 
              help='Axis to slice along (Z, Y, or X).')
@click.option('--file-format', 
              type=click.Choice(['tif', 'png'], case_sensitive=False), 
              default='png', 
              help='Output file format for slices.')
@click.option('--force-recompute', 
              is_flag=True, 
              default=False, 
              help='Force re-computation of the bounding box AND normalization, ignoring any cache.')
@click.option('--cache-dir', 
              type=click.Path(file_okay=False), 
              default=None, 
              help='Shared directory to store/load bounding box cache files (e.g., .bbox_cache_HY.json).')
@click.option('--batch-size', type=int, default=10, 
              help="Number of slices to process in each parallel batch.",
              show_default=True)
def main(raw_path, labels_path, csv_path, output_dir, crop_region, prefix, axis, file_format, force_recompute, cache_dir, batch_size):
    """
    Crops an OME-Zarr raw dataset to a bounding box (defined by labels), 
    then saves all 2D slices for each channel to disk as TIF or PNG.
    
    Caches the bounding box AND PER-CHANNEL normalization as .json in --cache-dir.
    """
    print(f"--- Starting Raw Slice Rendering ---")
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
            header = next(reader)
            header = [h.strip().lower() for h in header]
            
            try:
                id_col = header.index("id")
                acronym_col = header.index("acronym")
                parent_col = header.index("parent_structure_id")
                path_col = header.index('structure_id_path')
            except ValueError as e:
                print(f"Error: CSV missing required column. Found: {header}")
                print(f"Required: 'id', 'acronym', 'parent_structure_id', 'structure_id_path'")
                return
            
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
                    id_to_path[label_id] = row[path_col].strip()
                    
                except (ValueError, IndexError):
                    print(f"  Warning: Skipping malformed CSV row {i+2}: {row}")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return
    print(f"  Loaded {len(id_to_name_map)} region names and parent maps.")
    
    # --- 2. Open Zarr Arrays ---
    try:
        raw_data_dask = da.from_zarr(f"{raw_path}")
        labels_data_dask = da.from_zarr(f"{labels_path}/0")

        # --- RAW DATA SHAPE HANDLING ---
        if raw_data_dask.ndim == 5:
            print(f"Detected 5D raw data {raw_data_dask.shape}. Selecting first timepoint (T=0).")
            raw_data_dask = raw_data_dask[0]
        elif raw_data_dask.ndim != 4:
             raise ValueError(f"Raw data has unexpected shape {raw_data_dask.shape}. Expected 4D (C,Z,Y,X) or 5D (T,C,Z,Y,X).")
        
        # --- LABEL DATA SHAPE HANDLING ---
        if labels_data_dask.ndim == 4:
            if labels_data_dask.shape[0] == 1:
                print(f"Detected 4D label data {labels_data_dask.shape}. Squeezing first dimension.")
                labels_data_dask = labels_data_dask[0] # Squeeze (1, Z, Y, X) -> (Z, Y, X)
            else:
                pass 
        elif labels_data_dask.ndim != 3:
             raise ValueError(f"Label data has unexpected shape {labels_data_dask.shape}. Expected 3D (Z,Y,X) or 4D (T/C,Z,Y,X).")

        # --- DIMENSION ORDER & TRANSPOSING ---
        raw_spatial_shape = raw_data_dask.shape[1:] 
        label_shape = labels_data_dask.shape

        if raw_spatial_shape != label_shape:
            print(f"Shape mismatch detected: Raw spatial {raw_spatial_shape} vs Label {label_shape}")
            raise ValueError(f"Dimensions are mismatched and not a fixable permutation. "
                             f"Final shapes: Raw spatial {raw_spatial_shape} vs Label {labels_data_dask.shape}")

        if raw_data_dask.shape[1:] != labels_data_dask.shape:
            raise ValueError(f"Raw (L0) and Label spatial dimensions still do not match after fix: "
                             f"{raw_data_dask.shape[1:]} vs {labels_data_dask.shape}")

        print(f"Raw data (C, Z, Y, X) shape: {raw_data_dask.shape}")
        print(f"Label data (Z, Y, X) shape: {labels_data_dask.shape}")

    except Exception as e:
        print(f"Error opening Zarr stores: {e}")
        return

    # --- 3. Get Label IDs for Cropping ---
    crop_region_names = [name.strip() for name in crop_region.split(',')]
    if not crop_region_names:
        print(f"Error: --crop-region was empty or invalid.")
        return
        
    crop_label_ids = get_label_ids(crop_region_names, acronym_to_id, id_to_path)
    print(f"Crop region '{crop_region}' maps to label IDs: {crop_label_ids[:50]}... (total {len(crop_label_ids)})")

    # --- 4. Find Bounding Box (with Caching) ---
    bbox_slices = None
    cached_norm_ranges = None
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
        print(f"Found cache, loading from: {cache_path}")
        try:
            with open(cache_path, 'r') as f:
                bbox_cache_data = json.load(f)
            
            # Load BBox
            z_slice = slice(*bbox_cache_data['z_slice'])
            y_slice = slice(*bbox_cache_data['y_slice'])
            x_slice = slice(*bbox_cache_data['x_slice'])
            bbox_slices = (z_slice, y_slice, x_slice)
            print(f"BBox loaded: Z={z_slice}, Y={y_slice}, X={x_slice}")

            # Load Per-Channel Normalization (if it exists)
            cached_norm_ranges = bbox_cache_data.get('normalization_ranges')
            if cached_norm_ranges:
                print(f"Per-channel normalization loaded:")
                cached_norm_ranges = [tuple(r) for r in cached_norm_ranges]
                for c, (p_low, p_high) in enumerate(cached_norm_ranges):
                     print(f"  Channel {c}: [{p_low:.2f}, {p_high:.2f}]")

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

    # --- 5. Lazily Crop Data to BBox ---
    print("Applying lazy crop...")
    cropped_raw_dask = raw_data_dask[:, z_slice, y_slice, x_slice]

    # --- 6. Process and Save Slices ---
    output_prefix = prefix if prefix else cache_region_tag
    
    save_result = save_slices(
        cropped_raw_dask=cropped_raw_dask,
        output_dir=output_dir,
        prefix=output_prefix,
        axis=axis,
        file_format=file_format,
        normalization_ranges=cached_norm_ranges,
        batch_size=batch_size # <-- Pass new param
    )
    
    # --- 7. Update Cache ---
    if file_format == 'png' and save_result:
        new_norm_ranges = save_result
        if new_norm_ranges != cached_norm_ranges:
            print(f"Updating cache {cache_path} with new normalization values.")
            bbox_cache_data['normalization_ranges'] = new_norm_ranges
            with open(cache_path, 'w') as f:
                json.dump(bbox_cache_data, f, indent=2)

# --- --- --- --- --- --- --- --- --- --- --- ---
# ---        SCRIPT ENTRY POINT           ---
# --- --- --- --- --- --- --- --- --- --- --- ---

if __name__ == "__main__":
    main()
