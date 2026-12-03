#!/usr/bin/env python

import os
import json
import click
import numpy as np
import dask
import dask.array as da
from dask.array import coarsen
from dask.diagnostics import ProgressBar
from scipy.interpolate import griddata
import ngff_zarr as nz
import zarr

# ----------------------------
# helpers
# ----------------------------
def load_and_scale_points(registration_json, registration_scale):
    """Load registration points and scale the *reference* points to match the atlas used in --atlas-zarr-path."""
    with open(registration_json, "r") as f:
        mapping = json.load(f)
    reference_points = np.array(mapping["reference"])
    moving_points = np.array(mapping["moving"])

    # Scale ONLY the reference (atlas) points so they match the atlas in --atlas-zarr-path
    reference_points = reference_points * registration_scale
    print("registration_scale (applied to reference points only):", registration_scale, flush=True)
    return reference_points, moving_points


@click.command()
@click.option("--zarr-path", type=click.Path(exists=True), required=True,
              help="Path to the input OME-Zarr dataset (multichannel, C,Z,Y,X).")
@click.option("--atlas-zarr-path", type=click.Path(exists=True), required=True,
              help="Path to the Atlas OME-Zarr dataset (Z,Y,X).")
@click.option("--output-dir", type=click.Path(), required=True,
              help="Directory to create the output store; file will be 'warped_data.zarr' inside.")
@click.option("--registration-json", type=click.Path(exists=True), required=True,
              help="Path to the registration JSON file (keys: 'reference', 'moving').")
# Back-compat: keep --atlas-scale as an alias, but clarify semantics
@click.option("--registration-scale", "--atlas-scale", "registration_scale", default="1.0,1.0,1.0",
              help=("Scale factor (Z,Y,X) to apply to the *registration reference points* only, "
                    "so they match the atlas at --atlas-zarr-path. "
                    "Example: '10,10,10' if the registration used an atlas 10× smaller."))
@click.option("--chunks", default="64,64,64",
              help="Chunk size for (z,y,x), comma-separated, e.g. '128,256,256'.")
@click.option("--factors", default="2,2,2",
              help="Downsampling factors per axis (z,y,x) for multi-resolution pyramid.")
@click.option("--num-levels", default=7, type=int,
              help="Max number of downsampled levels in the pyramid.")
@click.option("--voxel-size", default="10.0,10.0,10.0",
              help="Voxel size (z,y,x) in physical units (e.g. micrometers) for metadata.")
@click.option("--ref-order",
    type=click.Choice(["zyx","yxz","xzy","zxy","yzx","xyz"]), default="zyx",
    help="Axis order of registration REFERENCE points in JSON (atlas-side).")
@click.option("--mov-order",
    type=click.Choice(["zyx","yxz","xzy","zxy","yzx","xyz"]), default="zyx",
    help="Axis order of registration MOVING points in JSON (raw-side).")
@click.option("--scheduler", type=click.Choice(["threads", "synchronous"], case_sensitive=False),
              default="threads", show_default=True,
              help="Dask scheduler. Use 'threads' for speed, 'synchronous' for debugging.")
def main(zarr_path, atlas_zarr_path, output_dir, registration_json, registration_scale, chunks, factors, num_levels, voxel_size, ref_order, mov_order, scheduler):
    """
    Transform raw OME-Zarr data into the atlas space using Dask map_blocks.

    IMPORTANT: The registration scale is applied ONLY to the reference points
    (atlas coordinates) from the registration JSON. The output grid size is the
    atlas zarr size exactly (no output up/down-scaling here).
    """

    # Keep Dask local (no distributed cluster) to avoid nested .compute() in workers
    dask.config.set({
        "array.slicing.split_large_chunks": False,
        "optimization.fuse.active": True,
    })

    os.makedirs(output_dir, exist_ok=True)

    print(f"==> Input Zarr: {zarr_path}", flush=True)
    print(f"    Atlas Zarr: {atlas_zarr_path}", flush=True)
    print(f"    Registration: {registration_json}", flush=True)
    print(f"    Output Dir: {output_dir}", flush=True)

    # ----------------------------
    # load data
    # ----------------------------
    multiscales = nz.from_ngff_zarr(zarr_path, validate=True)
    input_zarr = multiscales.images[0].data  # dask array (C,Z,Y,X)

    atlas_zarr_store = nz.from_ngff_zarr(atlas_zarr_path, validate=True)
    atlas_zarr = atlas_zarr_store.images[0].data  # dask array (Z,Y,X)

    print(f"Input shape (C,Z,Y,X): {input_zarr.shape}", flush=True)

    # ----------------------------
    # points & shapes
    # ----------------------------
    reg_scale = np.asarray([float(x) for x in registration_scale.split(",")], dtype=float)
    cz, cy, cx = [int(x) for x in chunks.split(",")]

    reference_points, moving_points = load_and_scale_points(registration_json, reg_scale)

    def reorder_to_zyx(arr, order):
        # order string tells how columns are laid out (e.g. 'yxz' means columns=[Y,X,Z])
        perm = [order.index('z'), order.index('y'), order.index('x')]
        return arr[:, perm]

    # 1) put both into Z,Y,X
    reference_points = reorder_to_zyx(reference_points, ref_order)
    moving_points    = reorder_to_zyx(moving_points,    mov_order)

    # Output spatial grid = atlas grid (no extra scaling)
    atlas_spatial = np.array(atlas_zarr.shape, dtype=int)      # (Z,Y,X)
    output_spatial = atlas_spatial.copy()
    num_channels = int(input_zarr.shape[0])

    output_shape = (num_channels, int(output_spatial[0]), int(output_spatial[1]), int(output_spatial[2]))
    # Chunk across all channels together (fewer tasks):
    chunk_shape = (num_channels, int(cz), int(cy), int(cx))

    print("Atlas shape (Z,Y,X):", tuple(atlas_zarr.shape), flush=True)
    print("Output shape (C,Z,Y,X):", output_shape, flush=True)
    print("Output chunks (C,Z,Y,X):", chunk_shape, flush=True)

    # ----------------------------
    # warping kernel
    # ----------------------------
    def warp_block(block, block_info=None):
        if block_info is None or not block_info:
            return block  # safety

        # Locate this block in output space
        loc = block_info[0]["array-location"]
        block_start = (loc[1][0], loc[2][0], loc[3][0])  # (z, y, x) start
        output_chunk_shape = (
            loc[1][1] - loc[1][0],
            loc[2][1] - loc[2][0],
            loc[3][1] - loc[3][0],
        )

        # Build output coords once per chunk (Z,Y,X indexing)
        output_coords = np.array(np.meshgrid(
            np.arange(block_start[0], block_start[0] + output_chunk_shape[0]),
            np.arange(block_start[1], block_start[1] + output_chunk_shape[1]),
            np.arange(block_start[2], block_start[2] + output_chunk_shape[2]),
            indexing="ij"
        )).reshape(3, -1).T

        # Interpolate from (scaled) reference_points -> moving_points
        input_coords = griddata(
            reference_points, moving_points, output_coords,
            method="linear", fill_value=-1
        )

        # Keep only valid integer input coordinates inside input_zarr
        int_input_coords = np.round(input_coords).astype(int)
        in_shape_spatial = np.array(input_zarr.shape[1:])  # (Z,Y,X)
        valid_mask = np.all(
            (int_input_coords >= 0) & (int_input_coords < in_shape_spatial),
            axis=1
        )

        if not np.any(valid_mask):
            return np.zeros(block.shape, dtype=block.dtype)

        valid_output_coords = output_coords[valid_mask]
        valid_input_coords = int_input_coords[valid_mask]

        # Single bounding box slice for all channels
        z_min, y_min, x_min = valid_input_coords.min(axis=0)
        z_max, y_max, x_max = valid_input_coords.max(axis=0) + 1

        # Pull subvolume locally to avoid nested distributed graphs
        sub = input_zarr[:, z_min:z_max, y_min:y_max, x_min:x_max]
        input_slice_all_channels = dask.compute(sub, scheduler="synchronous")[0]

        # Scatter into the output block
        full_output_chunk = np.zeros(block.shape, dtype=block.dtype)
        relative_coords = valid_input_coords - np.array([z_min, y_min, x_min])
        flat_output_indices = np.ravel_multi_index((
            valid_output_coords[:, 0] - block_start[0],
            valid_output_coords[:, 1] - block_start[1],
            valid_output_coords[:, 2] - block_start[2]
        ), dims=output_chunk_shape)

        for c in range(block.shape[0]):
            vals = input_slice_all_channels[
                c, relative_coords[:, 0], relative_coords[:, 1], relative_coords[:, 2]
            ]
            full_output_chunk[c].ravel()[flat_output_indices] = vals

        return full_output_chunk

    # ---------------------------------------------
    # Build & run warping - write directly to zarr without loading into memory
    # ---------------------------------------------
    output_dummy = da.zeros(output_shape, chunks=chunk_shape, dtype=input_zarr.dtype)
    print("Building Dask graph with map_blocks...", flush=True)
    warped = da.map_blocks(warp_block, output_dummy, dtype=input_zarr.dtype)

    out_path = os.path.join(output_dir, "warped_data.zarr")
    print(f"Graph built. Writing base level directly to zarr (no full memory load)...", flush=True)

    # Parse downsampling factors and other parameters first
    ds_factors = tuple(int(x) for x in factors.split(","))
    if len(ds_factors) != 3:
        raise click.BadParameter(f"factors: must be three comma-separated values, e.g. '2,2,2'")
    
    # Parse voxel size for metadata
    base_res = tuple(float(x) for x in voxel_size.split(","))
    if len(base_res) != 3:
        raise click.BadParameter(f"voxel-size: must be three comma-separated values, e.g. '10.0,10.0,10.0'")
    
    # Parse chunks for base level
    base_chunk = tuple(int(x) for x in chunks.split(","))
    if len(base_chunk) != 3:
        raise click.BadParameter(f"chunks: must be three comma-separated values, e.g. '128,256,256'")

    def mean_dtype(arr, **kwargs):
        return np.mean(arr, **kwargs).astype(arr.dtype)

    def target_chunks(shape_czyx, base=(1, *base_chunk)):
        return tuple(max(1, min(s, c)) for s, c in zip(shape_czyx, base))

    def downscale_block_czyx(data_czyx, facs_zyx):
        # factors apply to axes Z(1), Y(2), X(3); channel axis (0) untouched
        return coarsen(
            mean_dtype, data_czyx,
            {1: facs_zyx[0], 2: facs_zyx[1], 3: facs_zyx[2]},
            trim_excess=True
        )

    # ---------------------------------------------
    # Write base level (level 0) directly to zarr without loading into memory
    # ---------------------------------------------
    out_store = zarr.storage.LocalStore(out_path)
    # Force zarr v2 format by setting zarr_format=2 on the group
    root = zarr.group(store=out_store, overwrite=True, zarr_format=2)
    
    # Rechunk warped data for pyramid building
    d0 = warped.rechunk(target_chunks(warped.shape, base=(num_channels, *base_chunk)))
    
    # Write level 0 directly from dask array using group's create_array to ensure v2 format
    # Use no compression to avoid blosc library dependency issues with N5/BVV
    arr0 = root.create_array(
        "0",
        shape=warped.shape,  # (C,Z,Y,X)
        dtype=input_zarr.dtype,
        chunks=target_chunks(warped.shape, base=(num_channels, *base_chunk)),
        compressor=None,  # No compression to avoid blosc library issues
        overwrite=True
    )
    print("Writing level 0 to zarr...", flush=True)
    with dask.config.set(scheduler=scheduler):
        da.store(d0.astype(input_zarr.dtype), arr0, compute=True)
    
    print("Level 0 written. Building multi-resolution pyramid from zarr...", flush=True)
    
    # Now read level 0 from zarr as dask array for pyramid building
    d0 = da.from_zarr(arr0, chunks=target_chunks(warped.shape, base=(num_channels, *base_chunk)))

    scales = [d0]
    for lvl in range(num_levels):
        curr = scales[-1]
        # ensure we can reduce Z,Y,X further
        if all(curr.shape[i+1] // ds_factors[i] > 0 for i in range(3)):
            down = downscale_block_czyx(curr, ds_factors)
            down = down.rechunk(target_chunks(down.shape, base=(num_channels, *base_chunk)))
            print(f"Level {lvl+1}: shape={down.shape}, chunks={down.chunksize}", flush=True)
            scales.append(down)
        else:
            print(f"Stop at level {lvl+1}: cannot downscale from {curr.shape}", flush=True)
            break

    for i, a in enumerate(scales):
        print(f"Scale {i}: shape={a.shape}, chunks={a.chunksize}", flush=True)

    # ---------------------------------------------
    # Write remaining pyramid levels to Zarr v2
    # ---------------------------------------------
    with ProgressBar():
        for level, darr in enumerate(scales[1:], start=1):  # Start from level 1, level 0 already written
            name = str(level)
            # Use group's create_array to ensure v2 format
            # Use no compression to avoid blosc library dependency issues with N5/BVV
            arr = root.create_array(
                name,
                shape=darr.shape,  # (C,Z,Y,X)
                dtype=input_zarr.dtype,
                chunks=target_chunks(darr.shape, base=(num_channels, *base_chunk)),
                compressor=None,  # No compression to avoid blosc library issues
                overwrite=True
            )
            da.store(darr.astype(input_zarr.dtype), arr, compute=True)

    # ---------------------------------------------
    # Add NGFF (v0.4) metadata with channel axis
    # ---------------------------------------------
    axes = [
        {"name": "c", "type": "channel"},
        {"name": "z", "type": "space", "unit": "micrometer"},
        {"name": "y", "type": "space", "unit": "micrometer"},
        {"name": "x", "type": "space", "unit": "micrometer"},
    ]

    def abs_ds(level, facs_zyx):
        fz, fy, fx = (f ** level for f in facs_zyx)
        return 1, fz, fy, fx  # include C axis (no ds along C)

    def transforms_for_level(level):
        c, fz, fy, fx = abs_ds(level, ds_factors)
        scale = [1.0, base_res[0]*fz, base_res[1]*fy, base_res[2]*fx]
        translation = [0.0,
                       base_res[0]*(0.5*fz - 0.5),
                       base_res[1]*(0.5*fy - 0.5),
                       base_res[2]*(0.5*fx - 0.5)]
        return [
            {"type": "scale", "scale": scale},
            {"type": "translation", "translation": translation},
        ]

    datasets = [
        {"path": str(i), "coordinateTransformations": transforms_for_level(i)}
        for i in range(len(scales))
    ]

    # Get channel names from input zarr if available
    try:
        input_root = zarr.open(zarr_path, mode='r')
        if 'omero' in input_root.attrs and 'channels' in input_root.attrs['omero']:
            omero = {"channels": input_root.attrs['omero']['channels']}
        else:
            omero = {"channels": [{"label": f"channel_{i}"} for i in range(num_channels)]}
    except:
        omero = {"channels": [{"label": f"channel_{i}"} for i in range(num_channels)]}

    root.attrs["multiscales"] = [{
        "version": "0.4",
        "name": "Image",
        "axes": axes,
        "datasets": datasets,
    }]
    root.attrs["omero"] = omero

    print(f"\nDone: wrote multi-resolution OME-Zarr to {out_path}", flush=True)


if __name__ == "__main__":
    main()

