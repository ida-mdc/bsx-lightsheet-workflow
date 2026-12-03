import sys; sys.path.insert(0, sys.argv[1]); import gallery as g
R = sys.argv[2]; WT, Q = "G5217-S5", "G5182-S1"
def link(chan): return g.url(g.three_panel(g.with_atlas(g.pair_view(WT, Q, chan, ranges={'NeuN': (150, 1100), 'cFOS': (54, 350), 'tdTomato': (711, 6569)}, position=[2860, 2482.2, 2395.2], scale=2.4))))
t = open(f"{R}/README.md").read(); t = t[:t.index("## Figures")]
sec = f"""## Figures

### DMH: BsxWT vs BsxQ159K

Coronal DMH slices (x = 2860, mean of 20 µm; BsxWT yellow, BsxQ159K magenta, overlay right). Click an image to open it in Neuroglancer (left: 🟨 BsxWT, centre: both, right: 🟪 BsxQ159K).

**A: tdTomato** (lineage-traced cells: compact in WT, spread out in Q159K).

<a href="{link('tdTomato')}"><img src="doc/preprint-fig1A-tdTomato.png" alt="Fig. 1A style: coronal DMH, tdTomato, BsxWT vs BsxQ159K"></a>

**B: cFOS** (ectopic activation in Q159K).

<a href="{link('cFOS')}"><img src="doc/preprint-fig1B-cFOS.png" alt="Fig. 1B style: coronal DMH, cFOS, BsxWT vs BsxQ159K"></a>
"""
open(f"{R}/README.md", "w").write(t + sec)
