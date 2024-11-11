from album.runner.api import setup

# Define environment file for dependencies
env_file = """
channels:
  - conda-forge
dependencies:
  - python=3.11
  - tifffile
  - zarr
  - ome-zarr
  - numpy
  - scikit-image
  - dask
"""


def run():
    # Import necessary modules
    from album.runner.api import get_args
    import zarr
    import numpy as np
    from ome_zarr.io import parse_url
    import json
    import os
    from scipy.interpolate import griddata

    # Helper functions
    def load_points(registration_json):
        with open(registration_json, 'r') as file:
            mapping = json.load(file)
        reference_points = np.array(mapping['reference'])
        moving_points = np.array(mapping['moving'])
        return reference_points, moving_points

    def compute_affine_transform(reference_points, moving_points):
        ones = np.ones((reference_points.shape[0], 1))
        ref_homogeneous = np.hstack([reference_points, ones])
        moving_homogeneous = np.hstack([moving_points, ones])
        affine_matrix, _, _, _ = np.linalg.lstsq(ref_homogeneous, moving_homogeneous, rcond=None)
        return affine_matrix.T

    def apply_affine_transform(affine_matrix, points):
        ones = np.ones((points.shape[0], 1))
        points_homogeneous = np.hstack([points, ones])
        transformed_points = (affine_matrix @ points_homogeneous.T).T[:, :3]
        return transformed_points

    # Get arguments
    args = get_args()
    zarr_path = args.zarr_path  # Input OME-Zarr path
    output_dir = args.output_dir  # Output directory for warped OME-Zarr
    # tmp_dir = args.tmp_dir
    registration_json = args.registration_json
    chunk_size = tuple(int(x) for x in args.chunk_size.split(','))
    # factors = [int(x) for x in args.factors.split(',')]
    # num_levels = int(args.num_levels)

    # Load points and calculate the affine transformation matrix
    reference_points, moving_points = load_points(registration_json)
    affine_matrix = compute_affine_transform(reference_points, moving_points)
    inverse_affine_matrix = np.linalg.inv(affine_matrix)

    # Open input OME-Zarr and retrieve shape and dtype
    zarr_store = parse_url(zarr_path).store
    input_zarr_group = zarr.open(zarr_store, mode="r")

    # Access the specific dataset within the OME-Zarr structure
    dataset_key = list(input_zarr_group.array_keys())[0]
    input_zarr = input_zarr_group[dataset_key]
    raw_shape = input_zarr.shape

    # Initialize output Zarr store
    def warp_data_in_raw_space(output_zarr_path):
        # Create Zarr output store with the calculated transformed shape
        store = parse_url(output_zarr_path, mode="w").store
        root = zarr.group(store=store)
        warped_zarr = root.zeros(shape=raw_shape, chunks=chunk_size, dtype=input_zarr.dtype, name="0")

        # Track total number of chunks for progress
        total_chunks = (raw_shape[0] // chunk_size[0]) * (raw_shape[1] // chunk_size[1]) * (
                    raw_shape[2] // chunk_size[2])
        chunk_count = 0

        # Loop over chunks in transformed shape with correct boundary handling
        for z in range(0, raw_shape[0], chunk_size[0]):
            for y in range(0, raw_shape[1], chunk_size[1]):
                for x in range(0, raw_shape[2], chunk_size[2]):
                    # Print progress information
                    chunk_count += 1
                    print(
                        f"Processing chunk {chunk_count}/{total_chunks}..")

                    # Generate transformed coordinates for this chunk
                    transformed_coords = np.array(np.meshgrid(
                        np.arange(z, min(z + chunk_size[0], raw_shape[0])),
                        np.arange(y, min(y + chunk_size[1], raw_shape[1])),
                        np.arange(x, min(x + chunk_size[2], raw_shape[2])),
                        indexing='ij'
                    )).reshape(3, -1).T

                    ones = np.ones((reference_points.shape[0], 1))
                    lookup_reference_points_homogeneous = np.hstack([reference_points, ones])
                    reference_points_affine = (affine_matrix @ lookup_reference_points_homogeneous.T).T

                    # Interpolate coordinates in raw space using griddata
                    lookup_raw_coords = griddata(
                        moving_points, reference_points_affine, transformed_coords, method='linear', fill_value=0
                    )

                    # Apply the affine transformation to each interpolated point
                    final_coords_affine = lookup_raw_coords
                    final_coords = np.round(final_coords_affine[:, :3]).astype(int)

                    # Filter out-of-bounds coordinates
                    valid_mask = (
                            (final_coords[:, 0] >= 0) & (final_coords[:, 0] < raw_shape[0]) &
                            (final_coords[:, 1] >= 0) & (final_coords[:, 1] < raw_shape[1]) &
                            (final_coords[:, 2] >= 0) & (final_coords[:, 2] < raw_shape[2])
                    )

                    # Update valid coordinates for the transformed and raw space
                    valid_transformed_coords = transformed_coords[valid_mask]
                    valid_final_coords = final_coords[valid_mask]

                    # Map coordinates back to the label data
                    warped_zarr[valid_final_coords[:, 0],
                                valid_final_coords[:, 1],
                                valid_final_coords[:, 2]] = input_zarr[
                        valid_transformed_coords[:, 0],
                        valid_transformed_coords[:, 1],
                        valid_transformed_coords[:, 2]
                    ]

        for z in range(0, raw_shape[0], chunk_size[0]):
            for y in range(0, raw_shape[1], chunk_size[1]):
                for x in range(0, raw_shape[2], chunk_size[2]):

                    chunk = warped_zarr[z:z + chunk_size[0], y:y + chunk_size[1], x:x + chunk_size[2]]

                    # Interpolate unset points based on set points using nearest neighbor interpolation
                    mask = chunk != 0
                    # print("mask", mask)
                    missing_coords = np.array(np.nonzero(~mask)).T
                    set_coords = np.array(np.nonzero(mask)).T
                    if len(set_coords) == 0:
                        continue
                    # print("missing", missing_coords)
                    # print("set", set_coords)
                    set_values = chunk[set_coords[:, 0], set_coords[:, 1], set_coords[:, 2]]

                    # Interpolate missing points
                    interpolated_values = griddata(
                        set_coords, set_values, missing_coords, method='linear'
                    )
                    warped_zarr[missing_coords[:, 0] + z, missing_coords[:, 1] + y, missing_coords[:,
                                                                                    2] + x] = interpolated_values

        # Store affine transformation metadata
        warped_zarr.attrs['affine_transform'] = inverse_affine_matrix.tolist()
        return store

    # Output path for transformed OME-Zarr dataset
    output_zarr_path = os.path.join(output_dir, "warped_data.zarr")
    store = warp_data_in_raw_space(output_zarr_path)


setup(
    group="preprocessing",
    name="ome-zarr-raw-to-atlas",
    version="0.1.0-SNAPSHOT",
    album_api_version="0.5.5",
    title="OME-Zarr Raw to Atlas Warping",
    description="Transforms and saves raw OME-Zarr data into atlas space using affine transformation.",
    solution_creators=["Deborah Schmidt"],
    tags=["image processing", "ome-zarr"],
    license="MIT",
    args=[
        {"name": "zarr_path", "type": "string", "description": "Path to the input OME-Zarr dataset.", "required": True},
        {"name": "output_dir", "type": "string", "description": "Output directory for the OME-ZARR dataset.", "required": True},
        {"name": "registration_json", "type": "string", "description": "Path to the registration JSON file.", "required": True},
        {"name": "chunk_size", "type": "string", "default": "512,512,512", "description": "Chunk size as comma-separated integers."},
        {
            "name": "factors",
            "type": "string",
            "default": "2,2,2",
            "description": "Downsampling factors as comma-separated integers (e.g., 2,2,2).",
        },
        {
            "name": "num_levels",
            "type": "string",
            "default": "7",
            "description": "Number of downsampled levels.",
        }
    ],
    run=run,
    dependencies={'environment_file': env_file}
)
