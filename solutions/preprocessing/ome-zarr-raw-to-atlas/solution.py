from album.runner.api import setup

# Define environment file for dependencies
env_file = """
channels:
  - conda-forge
dependencies:
  - python=3.11
  - tifffile
  - zarr
  - numpy
  - scikit-image
  - dask
  - numcodecs
  - pip
  - pip:
    - ngff-zarr
    - requests
    - aiohttp
    - ngff-zarr[validate]
"""


def run():
    from album.runner.api import get_args
    import zarr
    import numpy as np
    import ngff_zarr as nz
    import os
    import json
    from scipy.interpolate import griddata

    def load_and_scale_points(registration_json, scale_factors):
        with open(registration_json, 'r') as file:
            mapping = json.load(file)
        reference_points = np.array(mapping['reference'])
        moving_points = np.array(mapping['moving'])

        # Convert from XYZ to ZYX
        # reference_points = reference_points[:, [2, 1, 0]]
        # moving_points = moving_points[:, [2, 1, 0]]

        # # Compute the inverse transformation (scale factors)
        # scale_factors = np.ptp(moving_points, axis=0) / np.ptp(reference_points, axis=0)

        reference_points = reference_points * scale_factors

        print("scale factors:", scale_factors)

        return reference_points, moving_points

    def inverse_warp_chunk(block_start, reference_points, moving_points, input_zarr, output_chunk_shape):
        # Generate coordinates for the current output chunk
        output_coords = np.array(np.meshgrid(
            np.arange(block_start[0], block_start[0] + output_chunk_shape[0]),
            np.arange(block_start[1], block_start[1] + output_chunk_shape[1]),
            np.arange(block_start[2], block_start[2] + output_chunk_shape[2]),
            indexing='ij'
        )).reshape(3, -1).T

        print("output_coords", output_coords[:10])

        # Map output coordinates back to input space using inverse interpolation
        input_coords = griddata(
            reference_points, moving_points, output_coords,
            method='linear', fill_value=-1
        )
        print("input_coords", input_coords[:10])

        # Initialize the chunk
        output_chunk = np.zeros(output_chunk_shape, dtype=input_zarr.dtype)

        # Filter valid input coordinates (within bounds of input_zarr)
        int_input_coords = np.round(input_coords).astype(int)
        valid_mask = np.all((int_input_coords >= 0) & (int_input_coords < np.array(input_zarr.shape)), axis=1)
        valid_output_coords = output_coords[valid_mask]
        valid_input_coords = int_input_coords[valid_mask]

        # Fetch a slice of the input dataset corresponding to the valid coordinates
        if valid_input_coords.size > 0:
            z_min, y_min, x_min = valid_input_coords.min(axis=0)
            z_max, y_max, x_max = valid_input_coords.max(axis=0) + 1

            # Load the input slice once
            input_slice = input_zarr[z_min:z_max, y_min:y_max, x_min:x_max].compute()

            # Map input values to the output chunk
            relative_coords = valid_input_coords - np.array([z_min, y_min, x_min])
            output_values = input_slice[relative_coords[:, 0], relative_coords[:, 1], relative_coords[:, 2]]

            # Flatten valid output coordinates and populate the output chunk
            flat_output_indices = np.ravel_multi_index((valid_output_coords[:, 0] - block_start[0],
                                                        valid_output_coords[:, 1] - block_start[1],
                                                        valid_output_coords[:, 2] - block_start[2]),
                                                       dims=output_chunk_shape)
            output_chunk.ravel()[flat_output_indices] = output_values

        return output_chunk

    # Get arguments
    args = get_args()
    zarr_path = args.zarr_path
    atlas_zarr_path = args.atlas_zarr_path
    output_dir = args.output_dir
    registration_json = args.registration_json
    scale_factors = [float(x) for x in args.atlas_scale.split(',')]
    chunks = [int(x) for x in args.chunks.split(',')]

    # Load and scale points
    reference_points, moving_points = load_and_scale_points(registration_json, scale_factors)

    # Open input and atlas Zarr datasets
    print("zarr_path", zarr_path)
    multiscales = nz.from_ngff_zarr(zarr_path, validate=True)
    input_zarr = multiscales.images[0].data
    atlas_zarr_store = nz.from_ngff_zarr(atlas_zarr_path, validate=True)
    atlas_zarr = atlas_zarr_store.images[0].data

    # Access raw chunk data
    # print(zarr_store)
    #
    # Find the coordinates where the value is not zero
    # print(input_zarr.info)
    print(f"Shape: {input_zarr.shape}")
    print(f"Dtype: {input_zarr.dtype}")
    print(f"Chunks: {input_zarr.chunks}")

    # Define output dataset shape and chunk size
    output_shape = np.ceil(np.array(atlas_zarr.shape) * scale_factors).astype(int)
    chunk_size = chunks
    output_path = os.path.join(output_dir, "warped_data.zarr")
    output_store = zarr.DirectoryStore(output_path)
    output_zarr = zarr.zeros(output_shape, chunks=chunk_size, dtype=input_zarr.dtype, store=output_store)

    print("Atlas shape:", atlas_zarr.shape)
    print("Input shape:", input_zarr.shape)
    print("Output shape:", output_zarr.shape)

    # Loop over output chunks
    for z in range(0, output_shape[0], chunk_size[0]):
        for y in range(0, output_shape[1], chunk_size[1]):
            for x in range(0, output_shape[2], chunk_size[2]):
                block_start = (z, y, x)
                output_chunk_shape = tuple(
                    min(chunk_size[dim], output_shape[dim] - block_start[dim]) for dim in range(3)
                )
                print(f"Processing chunk at {block_start} with shape {output_chunk_shape}")
                output_chunk = inverse_warp_chunk(block_start, reference_points, moving_points, input_zarr, output_chunk_shape)
                output_zarr[z:z+output_chunk_shape[0], y:y+output_chunk_shape[1], x:x+output_chunk_shape[2]] = output_chunk

    print(f"Warping complete. Output saved to {output_path}.")


setup(
    group="preprocessing",
    name="ome-zarr-raw-to-atlas",
    version="0.2.0-SNAPSHOT",
    album_api_version="0.5.5",
    title="OME-Zarr Raw to Scaled Atlas Warping",
    description="Transforms raw OME-Zarr data into atlas space using Dask for chunked warping.",
    solution_creators=["Deborah Schmidt"],
    tags=["image processing", "ome-zarr", "dask", "zarr"],
    license="MIT",
    args=[
        {"name": "zarr_path", "type": "string", "description": "Path to the input OME-Zarr dataset.", "required": True},
        {"name": "atlas_zarr_path", "type": "string", "description": "Path to the Atlas OME-Zarr dataset.",
         "required": True},
        {"name": "output_dir", "type": "string", "description": "Output directory for the OME-ZARR dataset.",
         "required": True},
        {"name": "registration_json", "type": "string", "description": "Path to the registration JSON file.",
         "required": True},
        {
            "name": "atlas_scale",
            "type": "string",
            "default": "1.0,1.0,1.0",
            "description": "Output size relative to atlas as comma-separated floats (e.g., 2.0,2.0,2.0).",
        },
        {
            "name": "chunks",
            "type": "string",
            "default": "64,64,64",
            "description": "Chunk size, comma separated",
        },
    ],
    run=run,
    dependencies={'environment_file': env_file}
)
