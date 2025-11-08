#!/usr/bin/env python3
import zarr
import dask.array as da
import numpy as np
import tifffile
import os
import click
import dask
from scipy.ndimage import find_objects
from skimage.segmentation import find_boundaries
import csv
from collections import defaultdict
import json

# --- --- --- --- --- --- --- --- --- --- --- ---
# ---         HELPER FUNCTIONS          ---
# --- --- --- --- --- --- --- --- --- --- --- ---

def get_label_ids(label_acronyms, acronym_to_id, id_to_path):
    """
    Expand one or more acronyms (e.g. 'HY', 'DMH') to the set of structure IDs
    for those regions *and all their descendants*, based on structure_id_path.
    """
    all_ids = set()
    normalized = {sid: (f"/{sid}/" if not p.startswith("/") else p) 
                    for sid, p in id_to_path.items()}

    for ac in label_acronyms:
        sid = acronym_to_id.get(ac)
        if sid is None:
            print(f"Warning: acronym '{ac}' not found in CSV; skipping.")
            continue
        token = f"/{sid}/"
        for child_sid, path in normalized.items():
            if token in path:
                all_ids.add(child_sid)
    return sorted(all_ids)

def find_bounding_box(labels_data_dask, label_ids_for_bbox):
    """
    Finds the 3D bounding box for a list of label IDs.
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
        z_min_val, z_max_val, y_min_val, y_max_val, x_min_val, x_max_val = dask.compute(
            z_min_task, z_max_task, y_min_task, y_max_task, x_min_task, x_max_task
        )
    
    except ValueError as e:
        if "zero-size array" in str(e):
            print(f"Warning: No pixels found for crop region labels. Cannot proceed.")
            return None
        else:
            print(f"An unexpected error occurred during bounding box computation: {e}")
            raise e

    z_slice = slice(int(z_min_val), int(z_max_val) + 1)
    y_slice = slice(int(y_min_val), int(y_max_val) + 1)
    x_slice = slice(int(x_min_val), int(x_max_val) + 1)
    
    print(f"BBox found: Z={z_slice}, Y={y_slice}, X={x_slice}")
    return (z_slice, y_slice, x_slice)

def generate_projections(region_name, cropped_raw_dask, cropped_labels_dask, label_ids_for_mask, output_dir):
    """
    Generates and saves max projections and borders for a specific region.
    """
    print(f"--- Processing masked projections for: '{region_name}' ---")
    
    num_channels = cropped_raw_dask.shape[0] # Get channel count

    # --- 1. Create Precise Mask (within crop) ---
    mask_in_crop = da.isin(cropped_labels_dask, label_ids_for_mask)

    # --- 2. Process Raw Data (Mask & Max Project) ---
    print("Computing masked raw projections...")
    
    mask_in_crop_4d = da.broadcast_to(mask_in_crop, cropped_raw_dask.shape)
    masked_raw_dask = da.where(mask_in_crop_4d, cropped_raw_dask, 0)

    proj_raw_xy = masked_raw_dask.max(axis=1).compute() # (C, Y, X)
    proj_raw_xz = masked_raw_dask.max(axis=2).compute() # (C, Z, X)
    proj_raw_yz = masked_raw_dask.max(axis=3).compute() # (C, Z, Y)
    
    projections = {'xy': proj_raw_xy, 'xz': proj_raw_xz, 'yz': proj_raw_yz}

    # --- 3. Process Label Data (Filter, Max Project & Find Borders) ---
    print("Computing label borders...")
    
    filtered_labels_dask = da.where(mask_in_crop, cropped_labels_dask, 0)

    label_proj_xy = filtered_labels_dask.max(axis=0).compute() # (Y, X)
    label_proj_xz = filtered_labels_dask.max(axis=1).compute() # (Z, X)
    label_proj_yz = filtered_labels_dask.max(axis=2).compute() # (Z, Y)
    
    border_xy = find_boundaries(label_proj_xy, mode='inner', background=0)
    border_xz = find_boundaries(label_proj_xz, mode='inner', background=0)
    border_yz = find_boundaries(label_proj_yz, mode='inner', background=0)

    borders = {'xy': border_xy, 'xz': border_xz, 'yz': border_yz}

    # --- 4. Save Results ---
    print(f"Saving results for '{region_name}' to {output_dir}")
    
    # <--- MODIFIED SECTION ---
    # Save raw projections (PER-CHANNEL TIFFs)
    for proj_name, proj_data_all_channels in projections.items():
        # proj_data_all_channels has shape (C, Y, X) or (C, Z, X) or (C, Z, Y)
        for c in range(num_channels):
            proj_data_channel = proj_data_all_channels[c, ...] # Select channel
            filename = f"{output_dir}/{region_name}_raw_proj_{proj_name}_c{c}.tif"
            tifffile.imwrite(filename, proj_data_channel)
    # <--- END MODIFIED SECTION ---

    # Save border projections (boolean mask converted to uint8)
    # (This is unchanged, borders are not per-channel)
    for proj_name, border_data in borders.items():
        filename = f"{output_dir}/{region_name}_border_proj_{proj_name}.tif"
        tifffile.imwrite(filename, border_data.astype(np.uint8) * 255)

# --- --- --- --- --- --- --- --- --- --- --- ---
# ---         MAIN CLICK FUNCTION         ---
# --- --- --- --- --- --- --- --- --- --- --- ---

@click.command()
@click.option('--raw-path', 
              type=click.Path(exists=True, file_okay=False), 
              required=True, 
              help='Path to the raw OME-Zarr store.')
@click.option('--labels-path', 
              type=click.Path(exists=True, file_okay=False), 
              required=True, 
              help='Path to the labels OME-Zarr store.')
@click.option('--csv-path', 
              type=click.Path(exists=True, dir_okay=False), 
              required=True, 
              help='Path to the atlas CSV for name/parent/path lookups.')
@click.option('--output-dir', 
              type=click.Path(file_okay=False), 
              required=True, 
              help='Path to save output TIFF files.')
@click.option('--regions', 
              required=True, 
              help='Comma-separated list of region acronyms to process (e.g., "DMH,TU").')
@click.option('--crop-region', 
              required=True, 
              help='The single region acronym to use for the bounding box (e.g., "HY").')
@click.option('--force-recompute',
              is_flag=True, 
              default=False, 
              help='Force re-computation of the bounding box, ignoring any cache.')
@click.option('--cache-dir',
              type=click.Path(file_okay=False), 
              default=None, 
              help='Shared directory to store/load bounding box cache files (e.g., .bbox_cache_HY.json).')
def main(raw_path, labels_path, csv_path, output_dir, regions, crop_region,
         force_recompute, cache_dir):
    """
    Generates masked 3D projections from OME-Zarr data based on label regions.
    
    This script first calculates a 3D bounding box based on the --crop-region
    (USING A CACHE if available), then lazily crops all data to that box. 
    Finally, it iterates through the --regions list, generating masked 
    max projections and border images for each one.
    """
    print(f"--- Starting Analysis ---")
    os.makedirs(output_dir, exist_ok=True)
    
    # --- 1. Load CSV Name/Parent/Path Maps ---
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
            except ValueError as e:
                print(f"Error: CSV missing required column. Found: {header}")
                print(f"Required: 'id', 'acronym', 'parent_structure_id'")
                return
            
            path_col = None
            if 'structure_id_path' in header:
                path_col = header.index('structure_id_path')
            else:
                print("Error: 'structure_id_path' column not found in CSV. This is required.")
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
    print(f"  Loaded {len(acronym_to_id)} region acronyms and paths.")
    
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
        
        # --- LABEL DATA SHAPE HANDLING (NEW FIX) ---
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
    print(f"Resolving --crop-region '{crop_region}'...")
    crop_region_names = [crop_region.strip()] 
    crop_label_ids = get_label_ids(crop_region_names, acronym_to_id, id_to_path)
    
    if not crop_label_ids:
        print(f"Error: --crop-region '{crop_region}' did not resolve to any IDs. Check CSV or acronym.")
        return
        
    print(f"Crop region '{crop_region}' maps to {len(crop_label_ids)} descendant IDs.")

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
        print(f"Found cache, loading from: {cache_path}")
        try:
            with open(cache_path, 'r') as f:
                bbox_cache_data = json.load(f)
            
            z_slice = slice(*bbox_cache_data['z_slice'])
            y_slice = slice(*bbox_cache_data['y_slice'])
            x_slice = slice(*bbox_cache_data['x_slice'])
            bbox_slices = (z_slice, y_slice, x_slice)
            print(f"BBox loaded: Z={z_slice}, Y={y_slice}, X={x_slice}")
            
            if 'normalization_ranges' in bbox_cache_data:
                print("  (Cache also contains normalization data, which this script will ignore)")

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
            try:
                if os.path.exists(cache_path):
                    with open(cache_path, 'r') as f:
                        old_data = json.load(f)
                        if 'normalization_ranges' in old_data:
                            bbox_cache_data['normalization_ranges'] = old_data['normalization_ranges']
                            print("  (Preserving existing normalization data in cache)")
            except Exception:
                pass 
                
            with open(cache_path, 'w') as f:
                json.dump(bbox_cache_data, f, indent=2)

    if bbox_slices is None:
        print("Could not find or compute bounding box. Exiting.")
        return
        
    (z_slice, y_slice, x_slice) = bbox_slices

    # --- 5. Lazily Crop Data to BBox ---
    print("Applying lazy crop...")
    cropped_labels_dask = labels_data_dask[z_slice, y_slice, x_slice]
    cropped_raw_dask = raw_data_dask[:, z_slice, y_slice, x_slice]

    # --- 6. Process Each Region ---
    regions_to_process_list = [r.strip() for r in regions.split(',')]
    print(f"\nProcessing {len(regions_to_process_list)} region(s): {regions_to_process_list}")

    for region_name in regions_to_process_list:
        
        print(f"\nResolving region '{region_name}'...")
        label_ids_for_mask = get_label_ids([region_name], acronym_to_id, id_to_path)
        
        if not label_ids_for_mask:
            print(f"Warning: No valid label IDs found for region '{region_name}'. Skipping.")
            continue
        
        print(f"Masking '{region_name}' with {len(label_ids_for_mask)} label IDs.")
        
        try:
            generate_projections(
                region_name=region_name,
                cropped_raw_dask=cropped_raw_dask,
                cropped_labels_dask=cropped_labels_dask,
                label_ids_for_mask=label_ids_for_mask,
                output_dir=output_dir
            )
        except Exception as e:
            print(f"Error processing region {region_name}: {e}")
            import traceback
            traceback.print_exc()

    print("\n--- Analysis Complete ---")

# --- --- --- --- --- --- --- --- --- --- --- ---
# ---     SCRIPT ENTRY POINT            ---
# --- --- --- --- --- --- --- --- --- --- --- ---

if __name__ == "__main__":
    main()
