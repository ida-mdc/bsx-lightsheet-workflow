import sys, json, shutil, os, re
S, R = sys.argv[1], sys.argv[2]
sys.path.insert(0, S); import gallery as g
regions = json.load(open(f"{S}/regions.json"))
NAMES = {"DMH": "Dorsomedial nucleus of the hypothalamus", "PH": "Posterior hypothalamic nucleus",
         "TU": "Tuberal nucleus", "TM": "Tuberomammillary nucleus"}
SQ = {"cyan": "🟦", "yellow": "🟨", "magenta": "🟪"}
D = g.DATASETS
def sq(s): return {"#00ffff": "🟦", "#ffff00": "🟨", "#ff00ff": "🟪"}[D[s][2]]
def thumb(href, png, alt, w=150): return f'<a href="{href}"><img src="doc/{png}.png" width="{w}" alt="{alt}"></a>'

# copy thumbnails into doc/, drop the superseded per-channel ones
for f in os.listdir(f"{R}/doc"):
    if re.match(r"G\d+-S\d-(cFOS|NeuN|tdTomato)\.png$", f): os.remove(f"{R}/doc/{f}")
for d in ("galc12", "galraw"):
    for f in os.listdir(f"{S}/{d}"):
        if not f.endswith("-NeuN.png"): shutil.copy(f"{S}/{d}/{f}", f"{R}/doc/{f}")

out = []
out.append("## Available Datasets\n")
out.append("Click a thumbnail to open it in [Neuroglancer](https://github.com/google/neuroglancer).\n")
out.append("| Dataset | Genotype | Colour in comparisons |\n|---|---|---|")
for s in g.ORDER: out.append(f"| {s} ({D[s][0]}) | {D[s][1]} | {sq(s)} {D[s][2][1:] and {'#00ffff':'cyan','#ffff00':'yellow','#ff00ff':'magenta'}[D[s][2]]} |")
out.append("\nChannels: **NeuN** (488 nm), **cFOS** (647 nm), **tdTomato** (561 nm).\n")

out.append("### Direct data access\n")
out.append("The Zarr volumes can be opened directly in any OME-Zarr client (napari, ome-zarr-py, Fiji, …):\n")
out.append("| Dataset | Unregistered (OME-Zarr) | Registered (OME-Zarr) |\n|---|---|---|")
for s in g.ORDER: out.append(f"| {D[s][0]} ({s}) | [{s}.ome.zarr]({g.B}/{s}/raw/{s}.ome.zarr) | [warped_data.zarr]({g.B}/{s}/atlas_space_v2/warped_data.zarr) |")
out.append(f"\nAtlas (Allen CCFv3 labels, 2.5 µm, Zarr v3): [atlas_ccf_2p5um.zarr]({g.B}/atlas_ccf_2p5um.zarr) · region names: [atlas_ccf_segment_properties]({g.B}/atlas_ccf_segment_properties/info)\n")

out.append("### Unregistered data\n")
out.append("The original stitched volumes converted to OME-Zarr (4 × 1.8 × 1.8 µm voxels), not registered to the atlas. NeuN green, cFOS blue, tdTomato red.\n")
out.append("| " + " | ".join(f"{D[s][0]} ({s})" for s in g.ORDER) + " |\n|" + "---|" * 3)
cells = []
for s in g.ORDER:
    u = g.url(g.dataset_composite(s, raw=True, position=g.RAW_CENTER[s], scale=g.RAW_SCALE)); cells.append(thumb(u, f"raw-{s}", f"{D[s][0]} unregistered"))
out.append("| " + " | ".join(cells) + " |\n")
out.append("#### PixelPatrol report\n")
out.append("Image metadata, intensity statistics and quality metrics of these volumes: [PixelPatrol report](https://pixelpatrol.app/viewer/?data=https%3A%2F%2Fdcache-doma-door01.desy.de%2FHelmholtz%2FHIP%2Fcollaborations%2FPixelPatrol%2Ftreier-091.parquet&group=name)\n")
out.append('<a href="https://pixelpatrol.app/viewer/?data=https%3A%2F%2Fdcache-doma-door01.desy.de%2FHelmholtz%2FHIP%2Fcollaborations%2FPixelPatrol%2Ftreier-091.parquet&group=name"><img src="doc/pixelpatrol-overview.png" width="800" alt="PixelPatrol report: image metadata, intensity statistics, quality metrics"></a>\n')

out.append("### Registered data\n")
out.append("Registered to the Allen Brain Atlas (CCFv3, 2.5 µm); hover for region names. NeuN green, cFOS blue, tdTomato red.\n")
out.append("| " + " | ".join(f"{D[s][0]} ({s})" for s in g.ORDER) + " |\n|" + "---|" * 3)
cells = []
for s in g.ORDER:
    u = g.url(g.with_atlas(g.dataset_composite(s, position=g.VIEW, scale=9))); cells.append(thumb(u, f"dataset-{s}", D[s][0]))
out.append("| " + " | ".join(cells) + " |\n")

out.append("### Whole-brain comparisons\n")
out.append("Each link opens the first brain (left), both overlaid (centre) and the second brain (right), in coronal and sagittal view.\n")
out.append("| Comparison | cFOS | tdTomato |\n|---|---|---|")
for a, b in g.PAIRS:
    cells = []
    for c in g.CHANS:
        u = g.url(g.three_panel(g.with_atlas(g.pair_view(a, b, c, position=g.VIEW, scale=9))))
        cells.append(thumb(u, f"pair-{D[a][0]}-{D[b][0]}-{c}", f"{D[a][0]} vs {D[b][0]} {c}", 200))
    out.append(f"| {sq(a)} {D[a][0]}<br>vs<br>{sq(b)} {D[b][0]} | " + " | ".join(cells) + " |")
out.append("")

out.append("### Regions\n")
out.append("The same comparisons, opened at the region; the selected region is not dimmed.\n")
for ac in ["DMH", "PH", "TU", "TM"]:
    out.append(f"#### {ac}: {NAMES[ac]}\n")
    out.append("| Comparison | cFOS | tdTomato |\n|---|---|---|")
    for a, b in g.PAIRS:
        cells = [thumb(g.url(g.three_panel(g.region_view(a, b, c, regions[ac], ac))), f"region-{ac}-{D[a][0]}-{D[b][0]}-{c}", f"{ac} {D[a][0]} vs {D[b][0]} {c}", 200) for c in g.CHANS]
        out.append(f"| {sq(a)} {D[a][0]}<br>vs<br>{sq(b)} {D[b][0]} | " + " | ".join(cells) + " |")
    out.append("")


HEADER = """# Whole-brain light-sheet atlas of the *Bsx* Q159K mouse

If you use this data, please cite: Treier, A.-C., Klasen, C., Kramer, M., Schmidt, D., Block, F., Gebhardt, J., Rojas Rusak, F., Farooqi, I. S. & Treier, M. [A human missense variant in BSX decouples circadian behaviour from metabolic rhythmicity while preserving lifespan in mice](https://doi.org/10.64898/2025.12.05.692520). *bioRxiv* (2025). doi:10.64898/2025.12.05.692520

The data was acquired and registered to the Allen Brain Atlas by [LifeCanvas Technologies](https://lifecanvastech.com/). The workflow in this repository does not include registration; it starts from the stitched volumes and the registered data.

"""
t = open(f"{R}/README.md").read()
head = HEADER; tail = t[t.index("## Figures"):]
open(f"{R}/README.md", "w").write(head + "\n".join(out) + "\n\n" + tail)
print("README written,", len("\n".join(out)), "chars")
