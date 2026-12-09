import sys; sys.path.insert(0, sys.argv[1]); import gallery as g
R = sys.argv[2]
WT, Q, KO = "G5217-S5", "G5182-S1", "G5111-S4"
RANGES = {'NeuN': (150, 1100), 'cFOS': (54, 350), 'tdTomato': (711, 6569)}
def link(a, b, chan): return g.url(g.three_panel(g.with_atlas(g.pair_view(a, b, chan, ranges=RANGES, position=[2860, 2482.2, 2395.2], scale=2.4))))
PAIRS = [(WT, Q, "BsxWT", "BsxQ159K", "🟨", "🟪", "yellow", "magenta"),
         (WT, KO, "BsxWT", "BsxKO", "🟨", "🟦", "yellow", "cyan"),
         (KO, Q, "BsxKO", "BsxQ159K", "🟦", "🟪", "cyan", "magenta")]
NOTES = {(WT, Q, "tdTomato"): " (lineage-traced cells: compact in WT, spread out in Q159K)", (WT, Q, "cFOS"): " (ectopic activation in Q159K)"}
t = open(f"{R}/README.md").read(); t = t[:t.index("## Figures")]
sec = "## Figures\n\n"
for a, b, na, nb, sa, sb, ca, cb in PAIRS:
    sec += f"""### DMH: {na} vs {nb}

Coronal DMH slices (x = 2860, mean of 20 µm; {na} {ca}, {nb} {cb}, overlay right). Click an image to open it in Neuroglancer (left: {sa} {na}, centre: both, right: {sb} {nb}).

"""
    for c in ("tdTomato", "cFOS"):
        note = NOTES.get((a, b, c), "")
        sec += f"""**{c}**{note}

<a href="{link(a, b, c)}"><img src="doc/dmh-{na}-{nb}-{c}.png" alt="Coronal DMH, {c}, {na} vs {nb}"></a>

"""
open(f"{R}/README.md", "w").write(t + sec.rstrip("\n") + "\n")
