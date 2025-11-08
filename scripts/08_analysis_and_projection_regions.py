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
from typing import List, Tuple, Dict, Any

# --- --- --- --- --- --- --- --- --- --- --- ---
# ---         HELPER FUNCTIONS               ---
# --- --- --- --- --- --- --- --- --- --- --- ---

def parse_voxel_size(voxel_size_um: str) -> Tuple[float, float, float]:
    """
    Parse voxel size string like "z,y,x" in micrometers.
    Returns (z_um, y_um, x_um) as floats.
    """
    parts = [p.strip() for p in voxel_size_um.split(',')]
    if len(parts) != 3:
        raise click.BadParameter("--voxel-size-um must be 'z,y,x' in micrometers, e.g. '5,2,2'")
    try:
        z_um, y_um, x_um = map(float, parts)
    except ValueError:
        raise click.BadParameter("--voxel-size-um values must be numeric")
    if z_um <= 0 or y_um <= 0 or x_um <= 0:
        raise click.BadParameter("--voxel-size-um values must be > 0")
    return z_um, y_um, x_um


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


def nanpercentile_dask(arr: da.Array, q: float) -> da.Array:
    """
    Compute a NaN-aware percentile over the *entire array* lazily.
    Dask's nanpercentile requires an explicit axis; we flatten to 1D
    and compute along axis=0 to avoid the NotImplementedError.
    """
    arr1d = arr.reshape(-1)
    return da.nanpercentile(arr1d, q, axis=0)


def compute_metrics(
    region_name: str,
    cropped_raw_dask: da.Array,
    mask_in_crop: da.Array,
    voxel_vol_um3: float,
    channel_names: List[str],
) -> List[Dict[str, Any]]:
    """
    Compute per-channel 3D metrics inside mask.
    Returns a list of metric dicts (one per channel).
    """
    
    # Broadcast mask to channels (C,Z,Y,X)
    mask4d = da.broadcast_to(mask_in_crop, cropped_raw_dask.shape)

    # Precompute counts (voxels in ROI) once
    voxels_in_mask = mask_in_crop.sum()
    volume_voxels = dask.compute(voxels_in_mask)[0]
    volume_um3 = volume_voxels * voxel_vol_um3

    results = []
    C = cropped_raw_dask.shape[0]

    # configure how stringent you want the “positive” definition to be
    k_sigma = 3.0   # e.g., mean + 3*std; tweakable or make it a CLI flag

    for c in range(C):
        # Restrict computations to ROI without creating huge intermediates
        I_masked = da.where(mask4d[c], cropped_raw_dask[c], 0)

        # Integrated intensity (sum) and mean
        s_task   = I_masked.sum()
        sumsq    = (I_masked.astype(np.float64) ** 2).sum()
        n_task   = voxels_in_mask  # same for all channels

        s_val, sumsq_val, n_val = dask.compute(s_task, sumsq, n_task)
        mean_val = (s_val / n_val) if n_val else 0.0
        var_val  = max((sumsq_val / n_val) - (mean_val ** 2), 0.0) if n_val else 0.0
        std_val  = np.sqrt(var_val)

        thr = float(mean_val + k_sigma * std_val)

        # Positive voxel count (again, only inside mask)
        npos_val = dask.compute((I_masked > thr).sum())[0]

        entry = {
            "region": region_name,
            "channel_index": c,
            "channel_name": channel_names[c] if channel_names and c < len(channel_names) else f"c{c}",
            "volume_vox": int(n_val),
            "volume_um3": float(volume_um3),
            "integrated_intensity": float(s_val),
            "integrated_intensity_um3": float(s_val * voxel_vol_um3),
            "mean_intensity": float(mean_val) if n_val else float('nan'),
            "npos_vox": int(npos_val),
            "density_pos_per_um3": (float(npos_val) / volume_um3) if volume_um3 > 0 else float('nan'),
            "threshold_used": thr,
            "threshold_mode": f"mean+{k_sigma}*std",
        }
        results.append(entry)

    return results


def save_metrics_csv(csv_path: str, rows: List[Dict[str, Any]]):
    """Append or create a CSV with metrics."""
    if not rows:
        return
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    header = list(rows[0].keys())
    write_header = not os.path.exists(csv_path)
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=header)
        if write_header:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def generate_projections(
    region_name: str,
    cropped_raw_dask: da.Array,
    cropped_labels_dask: da.Array,
    label_ids_for_mask: List[int],
    output_dir: str,
    save_max: bool = True,
    save_sum: bool = True,
    save_mean: bool = True,
) -> None:
    """
    Generates and saves projections (max/sum/mean) and borders for a specific region.
    Saves one TIFF per channel per view (xy/xz/yz).
    """
    print(f"--- Processing masked projections for: '{region_name}' ---")

    num_channels = cropped_raw_dask.shape[0]  # (C,Z,Y,X)

    # 1) Precise mask (within crop)
    mask_in_crop = da.isin(cropped_labels_dask, label_ids_for_mask)

    # 2) Mask raw data
    print("Computing masked raw projections…")
    mask_in_crop_4d = da.broadcast_to(mask_in_crop, cropped_raw_dask.shape)
    masked_raw_dask = da.where(mask_in_crop_4d, cropped_raw_dask, 0)

    # Helper to compute and optionally save a projection set
    def _compute_and_save(proj_name: str, reducer, norm_divisor=None):
        # reducer is a function that takes an array and an axis to reduce along
        axes = {
            'xy': 1,  # reduce Z
            'xz': 2,  # reduce Y
            'yz': 3,  # reduce X
        }
        results = {}
        for view, axis in axes.items():
            proj = reducer(masked_raw_dask, axis=axis)
            # If we want mean projection as display-friendly, divide by counts
            if norm_divisor is not None:
                proj = proj / norm_divisor[view]
            proj_np = proj.compute()  # shape depends on view: (C,Y,X) or (C,Z,X)/(C,Z,Y)
            results[view] = proj_np

            for c in range(num_channels):
                img = proj_np[c, ...]
                filename = f"{output_dir}/{region_name}_raw_{proj_name}_proj_{view}_c{c}.tif"
                tifffile.imwrite(filename, img.astype(img.dtype))
        return results

    # Precompute divisors for mean projections (number of slices collapsed)
    z_len, y_len, x_len = cropped_labels_dask.shape
    mean_div = {
        'xy': float(z_len),
        'xz': float(y_len),
        'yz': float(x_len),
    }

    projections = {}
    if save_max:
        projections['max'] = _compute_and_save('max', lambda a, axis: a.max(axis=axis))
    if save_sum:
        projections['sum'] = _compute_and_save('sum', lambda a, axis: a.sum(axis=axis))
    if save_mean:
        projections['mean'] = _compute_and_save(
            'mean',
            lambda a, axis: a.sum(axis=axis),
            norm_divisor=mean_div,
        )

    # 3) Label borders for overlays
    print("Computing label borders…")
    filtered_labels_dask = da.where(mask_in_crop, cropped_labels_dask, 0)
    label_proj_xy = filtered_labels_dask.max(axis=0).compute()  # (Y,X)
    label_proj_xz = filtered_labels_dask.max(axis=1).compute()  # (Z,X)
    label_proj_yz = filtered_labels_dask.max(axis=2).compute()  # (Z,Y)

    border_xy = find_boundaries(label_proj_xy, mode='inner', background=0)
    border_xz = find_boundaries(label_proj_xz, mode='inner', background=0)
    border_yz = find_boundaries(label_proj_yz, mode='inner', background=0)

    print(f"Saving borders for '{region_name}' → {output_dir}")
    borders = {'xy': border_xy, 'xz': border_xz, 'yz': border_yz}
    for proj_name, border_data in borders.items():
        filename = f"{output_dir}/{region_name}_border_proj_{proj_name}.tif"
        tifffile.imwrite(filename, border_data.astype(np.uint8) * 255)

    return  # mask is recomputed in caller for metrics


# --- --- --- --- --- --- --- --- --- --- --- ---
# ---             MAIN CLICK                 ---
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
@click.option('--voxel-size-um',
              default='1,1,1',
              show_default=True,
              help="Voxel size in micrometers as 'z,y,x'. Used for volume/intensity units.")
@click.option('--channel-names',
              default='',
              help="Optional comma-separated names for channels (maps by index).")
@click.option('--metrics-csv',
              default=None,
              help="Optional path to write per-region, per-channel metrics CSV.")
@click.option('--dataset', default=None, help='Dataset ID/name to write into the metrics CSV.')
@click.option('--save-max/--no-save-max', default=False, show_default=True, help='Save max projections.')
@click.option('--save-sum/--no-save-sum', default=False, show_default=True, help='Save sum projections.')
@click.option('--save-mean/--no-save-mean', default=True, show_default=True, help='Save mean (slice-normalized) projections.')

def main(raw_path, labels_path, csv_path, output_dir, regions, crop_region,
         force_recompute, cache_dir, voxel_size_um, channel_names, metrics_csv, dataset,
         save_max, save_sum, save_mean):
    """
    Generates masked 3D projections (max/sum/mean) from OME-Zarr data based on label regions,
    and computes per-channel 3D intensity metrics inside the ROI volume.

    Visuals (for figures): use 'mean' projections; they are the slice-normalized sum.
    Metrics (for stats): use integrated intensity and mean intensity computed in 3D.
    """
    print(f"--- Starting Analysis ---")
    os.makedirs(output_dir, exist_ok=True)

    # 0) Parse extras
    z_um, y_um, x_um = parse_voxel_size(voxel_size_um)
    voxel_vol_um3 = z_um * y_um * x_um
    chan_names = [c.strip() for c in channel_names.split(',')] if channel_names else []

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

        # --- LABEL DATA SHAPE HANDLING ---
        if labels_data_dask.ndim == 4:
            if labels_data_dask.shape[0] == 1:
                print(f"Detected 4D label data {labels_data_dask.shape}. Squeezing first dimension.")
                labels_data_dask = labels_data_dask[0]  # (Z,Y,X)
            else:
                pass
        elif labels_data_dask.ndim != 3:
             raise ValueError(f"Label data has unexpected shape {labels_data_dask.shape}. Expected 3D (Z,Y,X) or 4D (T/C,Z,Y,X).")

        # --- DIMENSION ORDER & TRANSPOSING ---
        raw_spatial_shape = raw_data_dask.shape[1:]
        label_shape = labels_data_dask.shape

        if raw_spatial_shape != label_shape:
            print(f"Shape mismatch detected: Raw spatial {raw_spatial_shape} vs Label {label_shape}")
            raise ValueError(f"Dimensions are mismatched and not a fixable permutation. \
                             Final shapes: Raw spatial {raw_spatial_shape} vs Label {labels_data_dask.shape}")

        if raw_data_dask.shape[1:] != labels_data_dask.shape:
            raise ValueError(f"Raw (L0) and Label spatial dimensions still do not match after fix: \
                             {raw_data_dask.shape[1:]} vs {labels_data_dask.shape}")

        print(f"Raw data (C, Z, Y, X) shape: {raw_data_dask.shape}")
        print(f"Label data (Z, Y, X) shape: {labels_data_dask.shape}")

    except Exception as e:
        print(f"Error opening Zarr stores: {e}")
        return

    # --- 3. Get Label IDs for Cropping ---
    print(f"Resolving --crop-region '{crop_region}'…")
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
            print("Forcing bounding box re-computation…")
        else:
            print(f"No cache found at {cache_path}. Computing new bounding box…")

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
    print("Applying lazy crop…")
    cropped_labels_dask = labels_data_dask[z_slice, y_slice, x_slice]
    cropped_raw_dask = raw_data_dask[:, z_slice, y_slice, x_slice]

    # --- 6. Process Each Region ---
    regions_to_process_list = [r.strip() for r in regions.split(',')]
    print(f"\nProcessing {len(regions_to_process_list)} region(s): {regions_to_process_list}")

    all_metric_rows: List[Dict[str, Any]] = []

    for region_name in regions_to_process_list:
        print(f"\nResolving region '{region_name}'…")
        label_ids_for_mask = get_label_ids([region_name], acronym_to_id, id_to_path)

        if not label_ids_for_mask:
            print(f"Warning: No valid label IDs found for region '{region_name}'. Skipping.")
            continue

        print(f"Masking '{region_name}' with {len(label_ids_for_mask)} label IDs.")

        try:
            # Save projections
            generate_projections(
                region_name=region_name,
                cropped_raw_dask=cropped_raw_dask,
                cropped_labels_dask=cropped_labels_dask,
                label_ids_for_mask=label_ids_for_mask,
                output_dir=output_dir,
                save_max=save_max,
                save_sum=save_sum,
                save_mean=save_mean,
            )

            # Compute metrics
            mask_in_crop = da.isin(cropped_labels_dask, label_ids_for_mask)
            rows = compute_metrics(
                region_name=region_name,
                cropped_raw_dask=cropped_raw_dask,
                mask_in_crop=mask_in_crop,
                voxel_vol_um3=voxel_vol_um3,
                channel_names=chan_names,
            )


            if dataset is None:
                # fallback: use the leaf of output_dir
                ds_id = os.path.basename(output_dir.rstrip(os.sep))
            else:
                ds_id = dataset
            for r in rows:
                r["dataset_id"] = ds_id


            all_metric_rows.extend(rows)

        except Exception as e:
            print(f"Error processing region {region_name}: {e}")
            import traceback
            traceback.print_exc()

    # --- 7. Write metrics CSV if requested ---
    if metrics_csv and all_metric_rows:
        print(f"Writing metrics CSV → {metrics_csv}")
        save_metrics_csv(metrics_csv, all_metric_rows)

    print("\n--- Analysis Complete ---")


# --- --- --- --- --- --- --- --- --- --- --- ---
# ---           SCRIPT ENTRY POINT            ---
# --- --- --- --- --- --- --- --- --- --- --- ---

if __name__ == "__main__":
    main()

