"""Fig. 1 style: coronal DMH slices (tdTomato, cFOS), BsxWT vs BsxQ159K, one image per row. Run from the repo root."""
import zarr, fsspec, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = "https://hifis-storage.desy.de/Helmholtz/HIP/collaborations/2405_MDC_Treier/public"
S = {"BsxWT": "G5217-S5", "BsxQ159K": "G5182-S1"}; COL = {"BsxWT": (1, 1, 0), "BsxQ159K": (1, 0, 1)}
X = 2860; ZC, YC, HALF = 2280, 2482, 380          # crop centred on the midline (z = 2280); the Neuroglancer links open at z = 2395
Z = (ZC - HALF, ZC + HALF); Y = (YC - 325, YC + 325)
CH = [("A", "tdTomato", 2, (711, 6569)), ("B", "cFOS", 1, (54, 350))]
d = {n: zarr.open(fsspec.get_mapper(f"{B}/{s}/atlas_space_v2/warped_data.zarr/0"), mode="r")[:, Z[0]:Z[1], Y[0]:Y[1], X - 4:X + 4].astype("float32").mean(-1)
     for n, s in S.items()}
def rgb(im, rng, col): return np.clip((im.T - rng[0]) / (rng[1] - rng[0]), 0, 1)[..., None] * np.array(col)
for lab, c, ci, rng in CH:
    a = rgb(d["BsxWT"][ci], rng, COL["BsxWT"]); b = rgb(d["BsxQ159K"][ci], rng, COL["BsxQ159K"])
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.2), facecolor="black")
    for j, (im, t) in enumerate([(a, "BsxWT"), (b, "BsxQ159K"), (1 - (1 - a) * (1 - b), "overlay (WT yellow, Q159K magenta)")]):
        ax[j].imshow(im); ax[j].axis("off"); ax[j].set_title(f"{c}: {t}", color="white", fontsize=10)
    ax[0].text(0.01, 0.99, lab, transform=ax[0].transAxes, color="white", fontsize=16, fontweight="bold", va="top")
    h = Y[1] - Y[0]; ax[0].plot([20, 220], [h - 25] * 2, color="white", lw=3); ax[0].text(120, h - 40, "500 µm", color="white", ha="center", fontsize=9)
    plt.tight_layout(); plt.savefig(f"doc/preprint-fig1{lab}-{c}.png", dpi=130, facecolor="black"); plt.close()
