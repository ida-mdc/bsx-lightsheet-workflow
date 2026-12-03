import os
import shutil
import click
import numpy as np
import tifffile
import zarr
import dask.array as da
from dask.array import coarsen
from dask.diagnostics import ProgressBar

def parse_triplet(text, cast=float, name="value"):
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise click.BadParameter(f"{name}: must be three comma-separated values, e.g. '4.0,1.8,1.8'")
    try:
        return tuple(cast(p) for p in parts)
    except Exception as e:
        raise click.BadParameter(f"{name}: {e}")

@click.command(context_settings=dict(show_default=True))
@click.option(
    "--channel", "channels",
    nargs=2, multiple=True, metavar="NAME TIFF_DIR",
    help="Channel name and its TIFF directory. Repeat per channel.",
    required=True,
)
@click.argument("zarr_path", type=click.Path())
@click.argument("ome_zarr_path", type=click.Path())
@click.option("--voxel-size", default="4.0,1.8,1.8",
              help="Voxel size (z,y,x) in physical units (e.g. micrometers).")
@click.option("--chunk-size", default="32,128,128",
              help="Base chunk size (z,y,x) kept across levels.")
@click.option("--factors", default="2,2,2",
              help="Downsampling factors per axis (z,y,x).")
@click.option("--num-levels", default=7, type=int,
              help="Max number of downsampled levels.")
@click.option("--batch-size", default=128, type=int,
              help="Slices to stream per write into raw Zarr per channel.")
@click.option("--overwrite", is_flag=True, default=False,
              help="Overwrite outputs if they exist.")
def main(channels, zarr_path, ome_zarr_path, voxel_size, chunk_size, factors, num_levels, batch_size, overwrite):
    """
    Combine multiple channel stacks into ONE OME-Zarr pyramid with CZYX arrays.

    --channel NAME TIFF_DIR   (repeat per channel)
    ZARR_PATH      path to intermediate Zarr v2 (stores raw per-channel)
    OME_ZARR_PATH  path to final OME-Zarr (single multiscale with channels)
    """
    # --- Parse options ---
    base_res   = parse_triplet(voxel_size, float, "voxel-size")   # (dz, dy, dx)
    base_chunk = parse_triplet(chunk_size, int,   "chunk-size")   # (cz, cy, cx)
    ds_factors = parse_triplet(factors, int,      "factors")      # (fz, fy, fx)

    # --- Validate channels & gather TIFFs ---
    chan_names = []
    chan_dirs  = []
    for name, tdir in channels:
        if name in chan_names:
            raise click.ClickException(f"Duplicate channel name: {name}")
        if not os.path.isdir(tdir):
            raise click.ClickException(f"Not a directory: {tdir}")
        tiffs = sorted([f for f in os.listdir(tdir) if f.lower().endswith((".tif", ".tiff"))])
        if not tiffs:
            raise click.ClickException(f"No TIFF files found in {tdir}")
        chan_names.append(name)
        chan_dirs.append((tdir, tiffs))

    # Probe first channel for shape/dtype
    first_dir, first_list = chan_dirs[0]
    first_img = tifffile.imread(os.path.join(first_dir, first_list[0]))
    if first_img.ndim != 2:
        raise click.ClickException(f"Expected 2D TIFF slices, got shape {first_img.shape}")
    height, width = first_img.shape
    common_dtype = first_img.dtype
    depths = [len(tiffs) for _, tiffs in chan_dirs]
    depth = depths[0]
    if any(d != depth for d in depths):
        raise click.ClickException(f"All channels must have same number of slices. Got {depths}.")
        if arr.shape != (height, width):
            raise click.ClickException(
                f"All channels must share same HxW. Found mismatch in {tdir}: {arr.shape} vs {(height,width)}"
            )
    print(f"Channels: {', '.join(chan_names)}")

    # --- Prepare outputs ---
    for p in (zarr_path, ome_zarr_path):
        if os.path.exists(p):
            if overwrite:
                print(f"Overwriting {p}")
                shutil.rmtree(p)
            else:
                raise click.ClickException(f"Output exists: {p} (use --overwrite to replace)")
    os.makedirs(os.path.dirname(os.path.abspath(zarr_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(ome_zarr_path)), exist_ok=True)

    # ---- Create raw Zarr (Zarr v2 API): store each channel separately ----
    raw_store = zarr.storage.LocalStore(zarr_path)
    raw_root = zarr.group(store=raw_store, overwrite=True)
    raw_group = raw_root.create_group("raw", overwrite=True)

    # Write per-channel raw volumes (Z,Y,X)
    for name, (tdir, tiffs) in zip(chan_names, chan_dirs):
        print(f"Writing raw for channel {name}")
        z_raw = zarr.create_array(
            store=raw_store,            
            name=name,
            shape=(depth, height, width),
            dtype=common_dtype,
            chunks=tuple(min(s, c) for s, c in zip((depth, height, width), base_chunk)),
            overwrite=True,
            chunk_key_encoding={"name": "v2", "separator": "/"}
        )
        for i in range(0, depth, batch_size):
            j = min(i + batch_size, depth)
            print(f"  {name}: loading slices {i}..{j-1}")
            batch = np.empty((j - i, height, width), dtype=common_dtype)
            for k, fname in enumerate(tiffs[i:j]):
                batch[k] = tifffile.imread(os.path.join(tdir, fname)).astype(common_dtype, copy=False)
            z_raw[i:j, :, :] = batch

    # ---- Build multiscale pyramid as CZYX ----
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

    # Stack channels along axis 0 (C)
    d_channels = []
    for name in chan_names:
        darr = da.from_array(raw_group[name], chunks=tuple(min(s, c) for s, c in zip(raw_group[name].shape, base_chunk)))
        d_channels.append(da.expand_dims(darr, axis=0))  # (1,Z,Y,X)
    d0 = da.concatenate(d_channels, axis=0)  # (C,Z,Y,X)
    d0 = d0.rechunk(target_chunks(d0.shape, base=(3, *base_chunk)))

    scales = [d0]
    for lvl in range(num_levels):
        curr = scales[-1]
        # ensure we can reduce Z,Y,X further
        if all(curr.shape[i+1] // ds_factors[i] > 0 for i in range(3)):
            down = downscale_block_czyx(curr, ds_factors)
            down = down.rechunk(target_chunks(down.shape, base=(3, *base_chunk)))
            print(f"Level {lvl+1}: shape={down.shape}, chunks={down.chunksize}")
            scales.append(down)
        else:
            print(f"Stop at level {lvl+1}: cannot downscale from {curr.shape}")
            break

    for i, a in enumerate(scales):
        print(f"Scale {i}: shape={a.shape}, chunks={a.chunksize}")

    # ---- Create OME-Zarr group (Zarr v2 API) with CZYX per level ----
    out_store = zarr.storage.LocalStore(ome_zarr_path)
    # Force zarr v2 format by setting zarr_format=2 on the group
    root = zarr.group(store=out_store, overwrite=True, zarr_format=2)

    with ProgressBar():
        for level, darr in enumerate(scales):
            name = str(level)
            arr = zarr.create_array(
                store=out_store,                
                name=name,
                shape=darr.shape,            # (C,Z,Y,X)
                dtype=common_dtype,
                chunks=target_chunks(darr.shape, base=(3, *base_chunk)),
                overwrite=True,
                chunk_key_encoding={"name": "v2", "separator": "/"}
            )
            da.store(darr.astype(common_dtype), arr, compute=True)

    # ---- NGFF (v0.4) metadata with channel axis ----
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

    # Optional channel labels (helps viewers)
    omero = {"channels": [{"label": name} for name in chan_names]}

    root.attrs["multiscales"] = [{
        "version": "0.4",
        "name": "Image",
        "axes": axes,
        "datasets": datasets,
    }]
    root.attrs["omero"] = omero

    print(f"Done: wrote {ome_zarr_path}")

if __name__ == "__main__":
    main()
