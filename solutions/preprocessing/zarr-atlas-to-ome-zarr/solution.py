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
    from dask.array import from_array, coarsen
    from dask.diagnostics import ProgressBar
    from ome_zarr.writer import write_multiscale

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
    zarr_path = args.zarr_path  # Input Zarr path
    name = args.name
    output_dir = args.output_dir  # Output directory for OME-Zarr
    registration_json = args.registration_json
    chunk_size = tuple(int(x) for x in args.chunk_size.split(','))
    factors = [int(x) for x in args.factors.split(',')]
    num_levels = int(args.num_levels)
    transform_scale = [float(x) for x in args.transform_scale.split(',')]

    # Load points and calculate the affine transformation matrix
    reference_points, moving_points = load_points(registration_json)
    affine_matrix = compute_affine_transform(reference_points, moving_points)
    inverse_affine_matrix = np.linalg.inv(affine_matrix)

    # Open input OME-Zarr and retrieve shape and dtype
    print("Opening", zarr_path, "for reading zarr..")
    zarr_store = zarr.DirectoryStore(zarr_path)

    # Now create multiscale data
    # Re-open the zarr array
    z = zarr.open_array(store=zarr_store, mode='r')

    # Rechunk the data before creating multiscale data
    d0 = from_array(z, chunks=chunk_size)

    # Create multiscale data
    scales = [d0]

    def mean_dtype(arr, **kwargs):
        return np.mean(arr, **kwargs).astype(arr.dtype)

    def downscale_block(data, factors):
        coarsening_factors = {i: f for i, f in enumerate(factors)}
        return coarsen(mean_dtype, data, coarsening_factors)

    for level in range(num_levels):
        current_shape = scales[-1].shape
        print(f"Current shape before downscaling at level {level + 1}: {current_shape}")
        if all(s // f > 0 for s, f in zip(current_shape, factors)):
            downscaled = downscale_block(scales[-1], factors)
            scales.append(downscaled)
            print(f"Shape after downscaling at level {level + 1}: {downscaled.shape}")
        else:
            print(f"Stopping coarsening as factors do not align with shape {current_shape}")
            break

    # Ensure each scale has different shapes
    for i, scale in enumerate(scales):
        print(f"Scale {i} shape: {scale.shape}")

    # Write the OME-ZARR data
    store = parse_url(output_dir, mode='w').store
    root = zarr.group(store=store)
    # Write OME-ZARR metadata
    axes = [
        {'name': 'z', 'type': 'space', 'unit': 'micrometer'},
        {'name': 'y', 'type': 'space', 'unit': 'micrometer'},
        {'name': 'x', 'type': 'space', 'unit': 'micrometer'}
    ]
    coordinate_transformations = []

    # Extract scaling factors from the diagonal
    scale_factors_affine = [inverse_affine_matrix[i, i] for i in range(3)]

    # Extract translation values from the last column of the affine matrix
    translation_affine = inverse_affine_matrix[:3, 3]

    for i, scale in enumerate(scales):
        scale_factors = tuple(
            (transform_scale[dim] * scales[0].shape[dim] / scale.shape[dim]) for dim in range(3)
        )

        # Combine affine scaling factors with additional scale
        combined_scale_factors = [scale_factors_affine[dim] * scale_factors[dim] for dim in range(3)]

        coordinate_transformations.append([
            {'type': 'scale', 'scale': combined_scale_factors},
            {'type': 'translation', 'translation': translation_affine.tolist()}
        ])

    # Write multiscale data
    with ProgressBar(dt=60):
        write_multiscale(
            [s.astype(d0.dtype) for s in scales],
            root,
            coordinate_transformations=coordinate_transformations,
            axes=axes,
            name=f"{name}"
        )


setup(
    group="preprocessing",
    name="zarr-atlas-to-ome-zarr",
    version="0.1.0-SNAPSHOT",
    album_api_version="0.5.5",
    title="OME-Zarr Raw to Atlas Warping",
    description="Transforms and saves raw OME-Zarr data into atlas space using affine transformation.",
    solution_creators=["Deborah Schmidt"],
    tags=["image processing", "ome-zarr"],
    license="MIT",
    args=[
        {"name": "zarr_path", "type": "string", "description": "Path to the input Zarr dataset.", "required": True},
        {"name": "name", "type": "string", "description": "Name of the dataset.", "required": True},
        {"name": "output_dir", "type": "string", "description": "Output directory for the OME-ZARR dataset.", "required": True},
        {"name": "registration_json", "type": "string", "description": "Path to the registration JSON file to recalculate the translation.", "required": True},
        {"name": "chunk_size", "type": "string", "default": "512,512,512", "description": "Chunk size as comma-separated integers."},
        {
            "name": "factors",
            "type": "string",
            "default": "2,2,2",
            "description": "Downsampling factors as comma-separated integers (e.g., 2,2,2).",
        },
        {
            "name": "transform_scale",
            "type": "string",
            "default": "4.0,1.8,1.8",
            "description": "Transformation scale as comma-separated floats (e.g., 4.0,1.8,1.8).",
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
