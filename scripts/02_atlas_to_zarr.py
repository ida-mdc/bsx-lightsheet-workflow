import os, shutil, math
import click
import numpy as np
import zarr
from numcodecs import Blosc

import itk  # pip install itk

def parse_triplet(text, cast=float, name="value"):
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise click.BadParameter(f"{name}: must be three comma-separated values, e.g. '64,256,256'")
    try:
        return tuple(cast(p) for p in parts)
    except Exception as e:
        raise click.BadParameter(f"{name}: {e}")

@click.command(context_settings=dict(show_default=True))
@click.argument("input_nrrd", type=click.Path(exists=True))
@click.argument("ome_zarr_path", type=click.Path())
@click.option("--upsample", default="4,4,4", help="Integer upsample factors (z,y,x), e.g. 4,4,4.")
@click.option("--base-voxel-size", default="10,10,10",
              help="Input voxel size (z,y,x) in micrometers (e.g. Allen 10,10,10).")
@click.option("--chunk-size", default="64,256,256",
              help="Zarr chunk size (z,y,x). Keep modest to limit memory.")
@click.option("--overwrite", is_flag=True, default=False, help="Overwrite output if exists.")
def main(input_nrrd, ome_zarr_path, upsample, base_voxel_size, chunk_size, overwrite):
    up_z, up_y, up_x = parse_triplet(upsample, int, "upsample")
    vox_in = parse_triplet(base_voxel_size, float, "base-voxel-size")
    cz, cy, cx = parse_triplet(chunk_size, int, "chunk-size")

    if os.path.exists(ome_zarr_path):
        if overwrite:
            shutil.rmtree(ome_zarr_path)
        else:
            raise click.ClickException(f"Output exists: {ome_zarr_path} (use --overwrite)")

    # --- Read input (streaming) ---
    # Use unsigned short. NOTE: Allen CCFv3 ids above 65535 (e.g. 484682470, 576073699) do NOT fit and wrap around
    # modulo 65536 (this produced the IA / ORBm6b collision at 1105). The atlas on dcache was written this way, so the
    # region lookups (regions.json, segment properties) use the wrapped ids. Changing this needs a re-upload of the atlas.
    PixelType = itk.US
    ImageType = itk.Image[PixelType, 3]
    img = itk.imread(input_nrrd, pixel_type=PixelType)  # ITK can stream subregions

    size_in = list(img.GetLargestPossibleRegion().GetSize())   # [x, y, z]
    spacing_in = list(img.GetSpacing())                        # [x, y, z] in µm (should be 10,10,10)
    sx, sy, sz = size_in
    # Convert to (Z,Y,X)
    z_in, y_in, x_in = sz, sy, sx

    # Output shape after upsample by integer repeat:
    z_out, y_out, x_out = z_in*up_z, y_in*up_y, x_in*up_x
    vox_out = (vox_in[0]/up_z, vox_in[1]/up_y, vox_in[2]/up_x)  # should be (2.5,2.5,2.5)

    # --- Create OME-Zarr root & scale0 array ---
    store = zarr.storage.LocalStore(ome_zarr_path)
    root = zarr.group(store=store, overwrite=True)

    chunks0 = (min(cz, z_out), min(cy, y_out), min(cx, x_out))
   
    arr0 = root.create_array(
        "0",
        shape=(z_out, y_out, x_out),
        dtype="uint16",
        chunks=chunks0,
        overwrite=True,
        chunk_key_encoding={"name": "v2", "separator": "/"}
    )

    # --- Stream in slabs along Z ---
    # Choose an input slab depth that keeps memory modest after upsample.
    # Each slab becomes (slab*up_z, y*up_y, x*up_x).
    # Tune slab_in to keep peak RAM (<~2-4 GB).
    slab_in = 8  # try 8; increase if you have more RAM/IO bandwidth

    ExtractType = itk.Image[PixelType, 3]
    RegionType = itk.ImageRegion[3]

    def write_slab(z0_in, z1_in):
        """Read input [z0_in:z1_in) slab, upsample, write to output Zarr."""
        # Build extraction region in ITK's index order (x,y,z)
        region = RegionType()
        index = itk.Index[3]()
        size  = itk.Size[3]()
        index[0] = 0;        size[0] = sx
        index[1] = 0;        size[1] = sy
        index[2] = z0_in;    size[2] = z1_in - z0_in
        region.SetIndex(index)
        region.SetSize(size)

        extractor = itk.ExtractImageFilter[ImageType, ImageType].New()
        extractor.SetInput(img)
        extractor.SetExtractionRegion(region)
        extractor.SetDirectionCollapseToSubmatrix()
        extractor.UpdateLargestPossibleRegion()  # triggers streaming read of the slab

        slab = extractor.GetOutput()
        # Convert to numpy as (Z,Y,X)
        slab_np = itk.GetArrayViewFromImage(slab)  # shape (z_in_slab, y_in, x_in), zero-copy view
        # Nearest-neighbor upsample by integer repeat (label-safe)
        up = np.repeat(np.repeat(np.repeat(slab_np, up_z, axis=0), up_y, axis=1), up_x, axis=2)
        # Write to correct Z-range in Zarr
        z0_out = z0_in * up_z
        z1_out = z1_in * up_z
        arr0[z0_out:z1_out, :, :] = up

    for z0 in range(0, z_in, slab_in):
        z1 = min(z_in, z0 + slab_in)
        print(f"Writing scale0 slab: z[{z0}:{z1}) -> Zarr[{z0*up_z}:{z1*up_z})")
        write_slab(z0, z1)

    # --- NGFF v0.4 metadata for single scale (labels) ---
    axes = [
        {"name": "z", "type": "space", "unit": "micrometer"},
        {"name": "y", "type": "space", "unit": "micrometer"},
        {"name": "x", "type": "space", "unit": "micrometer"},
    ]
    root.attrs["multiscales"] = [{
        "version": "0.4",
        "name": "Allen-CCFv3-labels-2p5um",
        "axes": axes,
        "datasets": [{
            "path": "0",
            "coordinateTransformations": [
                {"type": "scale", "scale": [vox_out[0], vox_out[1], vox_out[2]]}
            ],
        }],
        "type": "labels",
    }]

    print("Done. Scale 0 written.")
    print(f"Scale 0 voxel size (µm): {vox_out}")
    print(f"Output shape (Z,Y,X): {(z_out, y_out, x_out)}  chunks: {arr0.chunks}")

if __name__ == "__main__":
    main()

