import json, urllib.parse as up, itertools
B = "https://hifis-storage.desy.de/Helmholtz/HIP/collaborations/2405_MDC_Treier/public"
NG = "https://neuroglancer-demo.appspot.com/#!"
DATASETS = {"G5111-S4": ("BsxKO", "knockout", "#00ffff"),
            "G5182-S1": ("BsxQ159K", "amino acid mutant", "#ff00ff"),
            "G5217-S5": ("BsxWT", "wild type", "#ffff00")}
# channel: (label, index in c axis, display range from the pipeline's HY normalisation, colour in the composite)
CHANNELS = {"NeuN": ("488nm_NeuN", 0, (7, 1295), "#00ff00"),
            "cFOS": ("647nm_cFOS", 1, (6, 521), "#4a6cff"),
            "tdTomato": ("561nm_tdTomato", 2, (8, 11272), "#ff2a2a")}
LIMITS = {"gpuMemoryLimit": 2000000000, "systemMemoryLimit": 4000000000, "concurrentDownloads": 64, "crossSectionBackgroundColor": "#000000"}
DIMS = {"x": [2.5e-6, "m"], "y": [2.5e-6, "m"], "z": [2.5e-6, "m"]}
CENTER = [2640, 1600, 2280]

def shader(lo, hi, color):
    return ("#uicontrol invlerp normalized(range=[%d,%d])\n#uicontrol vec3 color color(default=\"%s\")\n"
            "void main() {\n  emitRGB(color * normalized());\n}" % (lo, hi, color))

def img(sample, chan, color, name):
    label, idx, (lo, hi), _ = CHANNELS[chan]
    return {"type": "image", "source": f"zarr://{B}/{sample}/atlas_space_v2/warped_data.zarr", "tab": "source",
            "shader": shader(lo, hi, color), "blend": "additive", "opacity": 1,
            "localDimensions": {"c'": [1, ""]}, "localPosition": [float(idx)], "name": name}

def base(layers, position=CENTER, scale=2, layout="4panel", extra=None):
    s = {"dimensions": DIMS, "position": position, "crossSectionScale": scale, "projectionScale": 16384,
         "layers": layers, "layout": layout, "layerListPanel": {"visible": True}}
    s.update(LIMITS); s["showDefaultAnnotations"] = False; s.update(extra or {}); return s       # no dataset bounding box


def dataset_view(sample, **kw):          # all 3 channels of one brain, colour coded
    ds = DATASETS[sample][0]
    return base([img(sample, c, CHANNELS[c][3], f"{ds} {CHANNELS[c][0]}") for c in ("NeuN", "cFOS", "tdTomato")], **kw)

COMPOSITE_RANGES = {"NeuN": (150, 1100), "cFOS": (30, 250), "tdTomato": (200, 1500)}   # whole-brain overviews (tissue medians ~580 / ~80 / ~370)
PAIR_RANGES = dict(COMPOSITE_RANGES)
REGION_RANGES = dict(COMPOSITE_RANGES, tdTomato=(711, 6569))   # region views: the tdTomato signal is much brighter there
def pair_view(a, b, chan, ranges=None, **kw):         # same channel of two brains in the brain colours
    layers = []
    for s in (a, b):
        l = img(s, chan, DATASETS[s][2], f"{DATASETS[s][0]} {CHANNELS[chan][0]}")
        lo, hi = (ranges or PAIR_RANGES)[chan]; l["shader"] = shader(lo, hi, DATASETS[s][2]); layers.append(l)
    return base(layers, **kw)

def thumb(state, layout="yz"):           # single panel, no UI
    s = json.loads(json.dumps(state)); s["layout"] = layout; s.pop("selectedLayer", None); s["layerListPanel"] = {"visible": False}
    s.update({"showAxisLines": False, "showDefaultAnnotations": False}); return s

def url(state):
    return NG + up.quote(json.dumps(state, separators=(",", ":")), safe="")

# ---------------- layout of the README gallery ----------------
ORDER = ["G5111-S4", "G5217-S5", "G5182-S1"]                  # KO, WT, Q159K
PAIRS = [("G5111-S4", "G5217-S5"), ("G5111-S4", "G5182-S1"), ("G5217-S5", "G5182-S1")]
CHANS = ["cFOS", "tdTomato"]
VIEW = [2560, 1600, 2280]                                      # x, y, z : coronal slice through the hypothalamus

RAW_DIMS = {"x": [1.8e-6, "m"], "y": [4e-6, "m"], "z": [1.8e-6, "m"]}   # output axes: front-back (raw y), top-bottom (raw z, 4 um), left-right (raw x)
# The raw volume is (z, y, x) = (left-right, front-back, top-bottom); the atlas is (z, y, x) = (left-right, top-bottom, front-back).
# The layer transform maps it onto atlas-like axes so that coronal / sagittal / horizontal views come out right:
# output x (front-back) = raw y, output y (top-bottom) = raw x, output z (left-right) = raw z.
# Rows = output dimensions (Neuroglancer orders them c, x, z, y here, found by testing); columns = raw dimensions (c, z, y, x) and offset.
RAW_TO_ATLAS_AXES = [[1, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 1, 0]]
RAW_CENTER = {s: [3500, 770, 3700] for s in ("G5111-S4", "G5217-S5", "G5182-S1")}   # (front-back, top-bottom, left-right): coronal slice through the hypothalamus
RAW_SCALE = 24

def dataset_composite(sample, raw=False, **kw):
    """One image layer, three channels (channel dimension c^): the shader colours each channel and adds them."""
    ds = DATASETS[sample][0]; head = []; terms = []
    for n, c in enumerate(("NeuN", "cFOS", "tdTomato")):
        lo, hi = COMPOSITE_RANGES[c]
        head.append(f'#uicontrol invlerp n{c}(range=[{lo},{hi}], channel=[{n}])')
        head.append(f'#uicontrol vec3 color{c} color(default="{CHANNELS[c][3]}")')
        head.append(f'#uicontrol bool show{c} checkbox(default=true)')      # show / hide this channel
        terms.append(f"(show{c} ? color{c} * n{c}() : vec3(0.0))")
    sh = "\n".join(head) + "\nvoid main() {\n  emitRGB(" + " + ".join(terms) + ");\n}"
    url_ = f"zarr://{B}/{sample}/raw/{sample}.ome.zarr" if raw else f"zarr://{B}/{sample}/atlas_space_v2/warped_data.zarr"
    src = {"url": url_,     # c becomes a channel dimension (c^)
           "transform": dict({"outputDimensions": (dict({"c^": [1, ""]}, **RAW_DIMS) if raw else
                                                   {"c^": [1, ""], "z": [2.5e-6, "m"], "y": [2.5e-6, "m"], "x": [2.5e-6, "m"]})},   # registered: native order z, y, x
                             **({"matrix": RAW_TO_ATLAS_AXES} if raw else {}))}
    if raw: kw["extra"] = dict(kw.get("extra") or {}, dimensions=RAW_DIMS)
    l = {"type": "image", "source": src, "tab": "source", "opacity": 1, "shader": sh, "name": f"{ds} (NeuN, cFOS, tdTomato)",
         "shaderControls": {"ntdTomato": {"range": list(COMPOSITE_RANGES["tdTomato"]), "window": [0, 9541]}}}
    st = base([l], **kw); l["tab"] = "rendering"
    st["selectedLayer"] = {"visible": True, "layer": l["name"], "side": "left", "row": 1}; return st

ATLAS = f"{B}/atlas_ccf_2p5um_gaps.zarr"      # labels with the region borders set to 0, used by every link
PROPS = f"precomputed://{B}/atlas_ccf_segment_properties"      # region names for the label ids

def atlas_layer(name="Atlas"):
    """Labels with region names: invisible (alpha 0) but hoverable, so hovering shows the region name."""
    return {"type": "segmentation", "source": [f"zarr3://{ATLAS}", PROPS], "tab": "source",
            "selectedAlpha": 0, "segments": [], "name": name}

def veil_layer(hidden=False):
    """Whole-brain views: 70% black where the atlas is 0 (region borders and background), transparent inside regions."""
    l = {"type": "image", "source": f"zarr3://{ATLAS}", "tab": "source", "opacity": 1, "name": "Atlas darkening (borders, background)",
         "shader": "void main() {\n  emitRGBA(vec4(0.0, 0.0, 0.0, toNormalized(getDataValue()) == 0.0 ? 0.7 : 0.0));\n}"}
    if hidden: l["archived"] = True
    return l

def with_atlas(state, veil="visible"):
    state["layers"].append(veil_layer(hidden=(veil == "hidden"))) if veil else None
    state["layers"].append(atlas_layer())
    return state

def spotlight_layer(ids, title):
    """One image layer on the atlas: selected region transparent, other regions 60% black,
    background and borders (value 0) 70% black. No hover highlighting; names come from the invisible Atlas layer."""
    cond = " || ".join(f"abs(v - {float(i)}) < 0.5" for i in ids)
    sh = ("void main() {\n  float v = toNormalized(getDataValue()) * 65535.0;\n"
          f"  emitRGBA(vec4(0.0, 0.0, 0.0, v < 0.5 ? 0.7 : (({cond}) ? 0.0 : 0.6)));\n}}")
    return {"type": "image", "source": f"zarr3://{ATLAS}", "tab": "source", "opacity": 1,
            "shader": sh, "name": f"Atlas ({title} highlight)"}

def region_view(a, b, chan, reg, title, px=330):
    """Centred on a voxel inside the region (left hemisphere), so that every cut passes through the region.
    The scale is chosen so that the whole region, both hemispheres, fits into px pixels around that point."""
    zp, yp, xp = reg["inside_left_zyx_0"]; (z0, z1), (y0, y1), _ = reg["bbox_zyx_0"]
    half = max(abs(z0 - zp), abs(z1 - zp), abs(y0 - yp), abs(y1 - yp))
    st = pair_view(a, b, chan, ranges=REGION_RANGES, position=[round(xp), round(yp), round(zp)], scale=max(1, round(2.2 * half / px, 1)))
    st["layers"].append(spotlight_layer(reg["ids"], title)); st["layers"].append(atlas_layer()); return st

SQUARE = {"#00ffff": "\U0001f7e6", "#ffff00": "\U0001f7e8", "#ff00ff": "\U0001f7ea"}   # colour legend in the layer names
SECOND_VIEW = "xy"      # coronal (yz) on top, below it sagittal (xy); "xz" would be the transverse plane

def three_panel(state, thumbnail=False):
    """Three columns: brain A alone, A + B mixed, brain B alone. Each column shows two views (coronal + SECOND_VIEW).
    The first two layers are the brains; all later layers (atlas darkening, region highlight, hover labels) are in every panel.
    The brain layers are renamed so that the layer list says which one is left and which one is right."""
    s = json.loads(json.dumps(state)); la, lb = s["layers"][0], s["layers"][1]
    col = {n: c for n, _, c in DATASETS.values()}; cname = {"#00ffff": "cyan", "#ff00ff": "magenta", "#ffff00": "yellow"}
    for l, side in ((la, "left"), (lb, "right")):
        ds = l["name"].split()[0]; l["name"] = f"{SQUARE[col[ds]]} {side}: {l['name']}"
    names = [l["name"] for l in s["layers"]]; a, b, rest = names[0], names[1], names[2:]
    def column(layers):
        return {"type": "column", "children": [{"type": "viewer", "layers": layers, "layout": "yz"},
                                                {"type": "viewer", "layers": layers, "layout": SECOND_VIEW}]}
    s["layout"] = {"type": "row", "children": [column([a] + rest), column([a, b] + rest), column([b] + rest)]}
    s["uiControlVisibility"] = {"showLayerPanel": False, "showTopBar": False} if thumbnail else {"showLayerPanel": False}
    if not thumbnail:   # hover values (region names) go into the Selection panel, below the layer list on the left
        s["layerListPanel"] = {"visible": True, "row": 0, "side": "left"}; s["selection"] = {"visible": True, "row": 1, "side": "left"}
        la["tab"] = "rendering"      # range sliders of the left brain, open below the Selection panel
        s["selectedLayer"] = {"visible": True, "layer": a, "side": "left", "row": 2}
    if thumbnail: s["layerListPanel"] = {"visible": False}; s.update({"showAxisLines": False, "showDefaultAnnotations": False})
    return s
