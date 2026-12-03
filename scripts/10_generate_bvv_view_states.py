#!/usr/bin/env python3
"""
Generate BVV view state files programmatically.

View states define the camera position and orientation for BigVolumeViewer rendering.
This script can generate:
1. Full dataset view - shows the entire volume centered
2. Region-specific views - zooms into specific atlas regions

View state format (3 lines):
  m,<12 doubles>  - row-major 3x4 affine transform matrix (viewer->world)
  proj,<0|1>      - projection type (0=perspective, 1=ortho)
  cam,<dCam>,<clipNear>,<clipFar>  - camera parameters
"""

import os
import json
import click
import numpy as np
import zarr
import dask
import dask.array as da
from pathlib import Path


def create_view_transform(center_z, center_y, center_x, scale_factor=1.0, view_angle='xy'):
    """
    Create a 3x4 affine transform matrix for BVV viewer->world transform.
    
    Based on the existing view state format, this creates a transform that:
    - Centers the view on the specified point
    - Scales appropriately
    - Sets up a standard viewing angle
    
    Parameters:
    -----------
    center_z, center_y, center_x : float
        Center point in world coordinates (micrometers)
    scale_factor : float
        Scale factor (smaller = more zoomed in)
    view_angle : str
        Viewing angle: 'xy' (top-down), 'xz' (front), 'yz' (side)
    
    Returns:
    --------
    matrix : list of 12 floats
        Row-major 3x4 affine transform matrix
    """
    # Base scale (similar to existing view state: ~0.227)
    base_scale = 0.227 * scale_factor
    
    # Create a simple transform matrix
    # This is a simplified version - in practice, BVV uses more complex transforms
    # For now, we'll create a transform that:
    # - Scales uniformly
    # - Translates to center the view
    
    # Start with identity-like matrix with scale
    matrix = np.zeros((3, 4))
    
    if view_angle == 'xy':
        # Top-down view (looking along Z axis)
        matrix[0, 0] = base_scale  # X scale
        matrix[1, 1] = base_scale  # Y scale
        matrix[2, 2] = base_scale  # Z scale
        matrix[0, 3] = center_x   # X translation
        matrix[1, 3] = center_y    # Y translation
        matrix[2, 3] = center_z    # Z translation
    elif view_angle == 'xz':
        # Front view (looking along Y axis)
        matrix[0, 0] = base_scale
        matrix[1, 2] = base_scale
        matrix[2, 1] = -base_scale
        matrix[0, 3] = center_x
        matrix[1, 3] = center_z
        matrix[2, 3] = center_y
    else:  # 'yz'
        # Side view (looking along X axis)
        matrix[0, 2] = base_scale
        matrix[1, 1] = base_scale
        matrix[2, 0] = -base_scale
        matrix[0, 3] = center_z
        matrix[1, 3] = center_y
        matrix[2, 3] = center_x
    
    # Return as row-major list of 12 values
    return matrix.flatten().tolist()


def find_region_bbox(atlas_zarr_path, region_label_ids, level=0):
    """
    Find the 3D bounding box for a list of region label IDs in the atlas.
    Uses memory-efficient method: mask.any() along axes instead of loading full mask.
    
    Parameters:
    -----------
    atlas_zarr_path : str
        Path to the atlas OME-Zarr file
    region_label_ids : list of int
        Label IDs to find bounding box for
    level : int
        Resolution level to use (0 = highest resolution)
    
    Returns:
    --------
    bbox : tuple of slices
        (z_slice, y_slice, x_slice) bounding box
    """
    import dask
    
    print(f"Finding bounding box for label IDs: {region_label_ids[:10]}... (showing first 10)")
    
    # Open atlas zarr
    root = zarr.open(atlas_zarr_path, mode='r')
    
    # Get the appropriate resolution level
    if 'multiscales' in root.attrs:
        datasets = root.attrs['multiscales'][0]['datasets']
        if level >= len(datasets):
            level = 0
        data_path = datasets[level]['path']
    else:
        data_path = '0'
    
    labels_data = da.from_zarr(root[data_path])
    
    # Create mask for region labels (lazy)
    mask = da.isin(labels_data, region_label_ids)
    
    # Memory-efficient bounding box: use mask.any() along axes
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
        print("Computing min/max bounds (this is the heavy step, but memory-efficient)...")
        z_min_val, z_max_val, y_min_val, y_max_val, x_min_val, x_max_val = dask.compute(
            z_min_task, z_max_task, y_min_task, y_max_task, x_min_task, x_max_task
        )
    except ValueError as e:
        if "zero-size array" in str(e):
            print(f"Warning: No pixels found for region labels. Cannot compute bounding box.")
            return None
        else:
            raise e
    
    z_slice = slice(int(z_min_val), int(z_max_val) + 1)
    y_slice = slice(int(y_min_val), int(y_max_val) + 1)
    x_slice = slice(int(x_min_val), int(x_max_val) + 1)
    
    print(f"BBox found: Z={z_slice}, Y={y_slice}, X={x_slice}")
    return (z_slice, y_slice, x_slice)


def get_label_ids_from_csv(csv_path, region_names):
    """
    Get label IDs for region names from the structure tree CSV.
    
    Parameters:
    -----------
    csv_path : str
        Path to structure_tree_safe_2017.csv
    region_names : list of str
        Region names/acronyms to look up
    
    Returns:
    --------
    label_ids : list of int
        Label IDs for the regions (including descendants)
    """
    import pandas as pd
    
    df = pd.read_csv(csv_path)
    
    # Map region names to IDs
    acronym_to_id = {}
    id_to_path = {}
    
    for _, row in df.iterrows():
        acronym = row.get('acronym', '')
        structure_id = row.get('id', None)
        structure_id_path = row.get('structure_id_path', '')
        
        if structure_id is not None and acronym:
            acronym_to_id[acronym] = structure_id
        if structure_id is not None and structure_id_path:
            id_to_path[structure_id] = structure_id_path
    
    # Get IDs for requested regions
    region_ids = []
    for name in region_names:
        if name in acronym_to_id:
            region_ids.append(acronym_to_id[name])
        else:
            print(f"Warning: Region '{name}' not found in CSV")
    
    # Expand to include all descendants
    all_ids = set(region_ids)
    for rid in region_ids:
        path = id_to_path.get(rid, '')
        if path:
            # Find all IDs whose path contains this region's path
            for sid, spath in id_to_path.items():
                if spath.startswith(path + '/'):
                    all_ids.add(sid)
    
    return sorted(list(all_ids))


def write_view_state(output_path, matrix, projection=0, dCam=3000.0, clipNear=1.0, clipFar=10000.0):
    """
    Write a view state file in BVV format.
    
    Parameters:
    -----------
    output_path : str
        Path to output .view file
    matrix : list of 12 floats
        Row-major 3x4 affine transform matrix
    projection : int
        0 for perspective, 1 for ortho
    dCam : float
        Camera distance
    clipNear : float
        Near clipping plane
    clipFar : float
        Far clipping plane
    """
    with open(output_path, 'w') as f:
        # Write matrix (12 values)
        f.write("m," + ",".join(f"{v:.6e}" for v in matrix) + "\n")
        # Write projection type
        f.write(f"proj,{projection}\n")
        # Write camera parameters
        f.write(f"cam,{dCam:.6e},{clipNear:.6e},{clipFar:.6e}\n")
    
    print(f"Wrote view state to: {output_path}")


@click.command()
@click.option("--zarr-path", type=click.Path(exists=True), required=True,
              help="Path to the warped OME-Zarr dataset (for getting dimensions)")
@click.option("--atlas-zarr-path", type=click.Path(exists=True),
              help="Path to the atlas OME-Zarr (required for region-specific views)")
@click.option("--csv-path", type=click.Path(exists=True),
              help="Path to structure_tree_safe_2017.csv (required for region-specific views)")
@click.option("--output-dir", type=click.Path(), required=True,
              help="Directory to write view state files")
@click.option("--view-type", type=click.Choice(["full", "region", "both"]), default="both",
              help="Type of view states to generate")
@click.option("--regions", default="TU",
              help="Comma-separated region names for region-specific views (e.g., 'TU,DMH')")
@click.option("--voxel-size", default="10.0,10.0,10.0",
              help="Voxel size (z,y,x) in micrometers for scaling")
@click.option("--zoom-factor", default=1.5, type=float,
              help="Zoom factor for region views (higher = more zoomed in)")
def main(zarr_path, atlas_zarr_path, csv_path, output_dir, view_type, regions, voxel_size, zoom_factor):
    """
    Generate BVV view state files programmatically.
    
    Examples:
    ---------
    # Generate full view and region views:
    python 10_generate_bvv_view_states.py \\
        --zarr-path results/03_Atlas_Space_Warped_ZarrV2/G5111-S4/scale10.zarr/warped_data.zarr \\
        --atlas-zarr-path results/02_Atlas_Zarr/atlas_ccf_2p5um.zarr \\
        --csv-path data/structure_tree_safe_2017.csv \\
        --output-dir data/view_states \\
        --view-type both \\
        --regions TU,DMH
    
    # Generate only full view:
    python 10_generate_bvv_view_states.py \\
        --zarr-path results/03_Atlas_Space_Warped_ZarrV2/G5111-S4/scale10.zarr/warped_data.zarr \\
        --output-dir data/view_states \\
        --view-type full
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Parse voxel size
    voxel_sizes = tuple(float(x) for x in voxel_size.split(","))
    if len(voxel_sizes) != 3:
        raise click.BadParameter("voxel-size must be three comma-separated values")
    
    # Open zarr to get dimensions
    root = zarr.open(zarr_path, mode='r')
    if 'multiscales' in root.attrs:
        datasets = root.attrs['multiscales'][0]['datasets']
        data_path = datasets[0]['path']  # Use highest resolution
    else:
        data_path = '0'
    
    data = da.from_zarr(root[data_path])
    shape = data.shape  # (C, Z, Y, X) or (Z, Y, X)
    
    if len(shape) == 4:
        # Remove channel dimension for spatial calculations
        z_size, y_size, x_size = shape[1], shape[2], shape[3]
    else:
        z_size, y_size, x_size = shape[0], shape[1], shape[2]
    
    print(f"Dataset shape: {shape}")
    print(f"Spatial dimensions (Z, Y, X): ({z_size}, {y_size}, {x_size})")
    print(f"Voxel size (Z, Y, X): {voxel_sizes} micrometers")
    
    # Calculate center in physical units (micrometers)
    center_z = (z_size * voxel_sizes[0]) / 2.0
    center_y = (y_size * voxel_sizes[1]) / 2.0
    center_x = (x_size * voxel_sizes[2]) / 2.0
    
    # Calculate approximate size for camera distance
    max_dim = max(z_size * voxel_sizes[0], y_size * voxel_sizes[1], x_size * voxel_sizes[2])
    dCam_full = max_dim * 1.5  # Camera distance to see full volume
    
    # --- Generate Full Dataset View ---
    if view_type in ["full", "both"]:
        print("\n=== Generating Full Dataset View ===")
        
        # Create transform for full dataset view (xy view = top-down)
        # Scale factor: larger dataset needs smaller scale to fit
        scale_factor = 1.0 / max(z_size, y_size, x_size) * 1000.0  # Adjust based on size
        
        matrix = create_view_transform(
            center_z, center_y, center_x,
            scale_factor=scale_factor,
            view_angle='xy'
        )
        
        output_path = os.path.join(output_dir, "full_dataset.view")
        write_view_state(output_path, matrix, projection=0, dCam=dCam_full)
    
    # --- Generate Region-Specific Views ---
    if view_type in ["region", "both"]:
        if not atlas_zarr_path or not csv_path:
            raise click.BadParameter("--atlas-zarr-path and --csv-path are required for region views")
        
        print("\n=== Generating Region-Specific Views ===")
        
        region_names = [r.strip() for r in regions.split(",")]
        print(f"Regions: {region_names}")
        
        # Get label IDs for regions
        label_ids = get_label_ids_from_csv(csv_path, region_names)
        print(f"Found {len(label_ids)} label IDs (including descendants)")
        
        if not label_ids:
            print("Warning: No label IDs found. Skipping region views.")
        else:
            # Find bounding box for regions
            bbox = find_region_bbox(atlas_zarr_path, label_ids)
            
            if bbox is None:
                print("Warning: Could not compute bounding box. Skipping region views.")
            else:
                z_slice, y_slice, x_slice = bbox
                
                # Calculate region center in physical units
                region_center_z = ((z_slice.start + z_slice.stop) / 2.0) * voxel_sizes[0]
                region_center_y = ((y_slice.start + y_slice.stop) / 2.0) * voxel_sizes[1]
                region_center_x = ((x_slice.start + x_slice.stop) / 2.0) * voxel_sizes[2]
                
                # Calculate region size for camera distance
                region_size_z = (z_slice.stop - z_slice.start) * voxel_sizes[0]
                region_size_y = (y_slice.stop - y_slice.start) * voxel_sizes[1]
                region_size_x = (x_slice.stop - x_slice.start) * voxel_sizes[2]
                region_max_dim = max(region_size_z, region_size_y, region_size_x)
                dCam_region = region_max_dim * zoom_factor
                
                # Create transform centered on region
                # Scale factor: smaller region needs larger scale (more zoom)
                region_scale_factor = zoom_factor / region_max_dim * 1000.0
                
                matrix = create_view_transform(
                    region_center_z, region_center_y, region_center_x,
                    scale_factor=region_scale_factor,
                    view_angle='xy'
                )
                
                # Generate one view state per region (or combined)
                region_tag = "_".join(region_names)
                output_path = os.path.join(output_dir, f"region_{region_tag}.view")
                write_view_state(output_path, matrix, projection=0, dCam=dCam_region)
    
    print(f"\nDone! View states written to: {output_dir}")


if __name__ == "__main__":
    main()

