#!/usr/bin/env python

import os
import json
import click
import numpy as np
import dask
import dask.array as da
from scipy.interpolate import griddata
import ngff_zarr as nz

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
@click.option("--ref-order",
    type=click.Choice(["zyx","yxz","xzy","zxy","yzx","xyz"]), default="zyx",
    help="Axis order of registration REFERENCE points in JSON (atlas-side).")
@click.option("--mov-order",
    type=click.Choice(["zyx","yxz","xzy","zxy","yzx","xyz"]), default="zyx",
    help="Axis order of registration MOVING points in JSON (raw-side).")
@click.option("--scheduler", type=click.Choice(["threads", "synchronous"], case_sensitive=False),
              default="threads", show_default=True,
              help="Dask scheduler. Use 'threads' for speed, 'synchronous' for debugging.")
def main(zarr_path, atlas_zarr_path, output_dir, registration_json, registration_scale, chunks, ref_order, mov_order, scheduler):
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
    # Build & run
    # ---------------------------------------------
    output_dummy = da.zeros(output_shape, chunks=chunk_shape, dtype=input_zarr.dtype)
    print("Building Dask graph with map_blocks...", flush=True)
    warped = da.map_blocks(warp_block, output_dummy, dtype=input_zarr.dtype)

    out_path = os.path.join(output_dir, "warped_data.zarr")
    print(f"Graph built. Starting computation and saving to {out_path}", flush=True)

    with dask.config.set(scheduler=scheduler):
        warped.to_zarr(out_path, overwrite=True, compute=True)

    print("\nWarping complete.", flush=True)


if __name__ == "__main__":
    main()

