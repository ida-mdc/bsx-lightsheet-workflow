#!/usr/bin/env python3
import argparse, csv, os, sys, glob
from collections import defaultdict, OrderedDict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

def darken(color, factor=0.7):
    """Return a darker variant of an arbitrary Matplotlib color string."""
    try:
        rgb = np.array(mcolors.to_rgb(color))
        return tuple((rgb * factor).clip(0, 1))
    except Exception:
        return color

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-csv", required=True, nargs="+",
                    help="CSV file(s) or glob pattern(s), e.g. results/08_Metrics/*.csv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--datasets", required=True,
                    help="Comma-separated dataset IDs in desired order (must match dataset_id in CSVs)")
    ap.add_argument("--dataset-names", required=True,
                    help="Comma-separated display names matching datasets order")
    ap.add_argument("--channels", required=True,
                    help="Comma-separated channel names in order (pretty names); fallback to c{index} if absent in CSV")
    ap.add_argument("--dataset-colors", default="",
                    help="Comma-separated map 'Name:color,Name:color' using display names")
    return ap.parse_args()

def safe_name(s): return "".join(c if c.isalnum() or c in "._-" else "_" for c in s)

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Expand all CSV patterns
    files = []
    for pat in args.metrics_csv:
        files.extend(glob.glob(pat))
    files = sorted(set(files))
    if not files:
        print(f"[plot_metrics] No CSV files matched: {args.metrics_csv}", file=sys.stderr)
        sys.exit(2)

    # Orders & display names
    ds_order_ids   = args.datasets.split(",")               # e.g. ["G5111-S4","G5182-S1","G5217-S5"]
    ds_display     = args.dataset_names.split(",")          # e.g. ["BsxKO","BsxQ159K","BsxWT"]
    ds_id_to_name  = OrderedDict(zip(ds_order_ids, ds_display))
    channels_pretty= args.channels.split(",")               # e.g. ["488nm_NeuN","647nm_cFOS","561nm_tdTomato"]

    # Dataset colors keyed by *display name*
    name_to_color = {}
    if args.dataset_colors:
        for kv in args.dataset_colors.split(","):
            if ":" in kv:
                k,v = kv.split(":",1)
                name_to_color[k] = v

    # metrics[region][channel_key][dataset_id] = row(dict)
    metrics = defaultdict(lambda: defaultdict(dict))
    all_regions = set()

    # Read CSVs
    for path in files:
        with open(path, newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                region = row["region"]
                ch_key = row.get("channel_name") or f'c{row.get("channel_index","")}'
                ds     = row.get("dataset_id")
                if not ds:
                    # fallback to filename stem
                    ds = os.path.splitext(os.path.basename(path))[0]
                metrics[region][ch_key][ds] = row
                all_regions.add(region)

    regions = sorted(all_regions)  # order as you like

    def grouped_bar_plot(channel_pretty, channel_fallback_key, metric_key, ylabel, out_png):
        # Build Y for each dataset over all regions
        x = np.arange(len(regions), dtype=float)
        D = len(ds_order_ids)
        if D == 0 or len(regions) == 0:
            return
        width = min(0.8 / D, 0.25)

        fig = plt.figure(figsize=(max(6, 1.0*len(regions)+2), 4.5))

        for j, ds_id in enumerate(ds_order_ids):
            disp_name = ds_id_to_name[ds_id]
            color = darken(name_to_color.get(disp_name, None), 0.7)
            ys = []
            for reg in regions:
                ch_dict = metrics.get(reg, {})
                # choose pretty name first, else fallback c{idx}
                row = None
                if channel_pretty in ch_dict and ds_id in ch_dict[channel_pretty]:
                    row = ch_dict[channel_pretty][ds_id]
                elif channel_fallback_key in ch_dict and ds_id in ch_dict[channel_fallback_key]:
                    row = ch_dict[channel_fallback_key][ds_id]
                ys.append(float(row.get(metric_key, "nan")) if row else np.nan)

            offset = (j - (D-1)/2) * width
            plt.bar(x + offset, ys, width, label=disp_name, color=color)

        plt.xticks(x, regions, rotation=30, ha="right")
        plt.ylabel(ylabel)
        plt.title(f"{channel_pretty}")
        plt.legend(
            title="Dataset",
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=False,
        )
        plt.tight_layout(rect=[0, 0, 0.8, 1])
        fig.savefig(os.path.join(args.out_dir, out_png), dpi=200)
        plt.close(fig)

    # For each channel index: make two plots (integrated, mean). No threshold/pos-density plots.
    for idx, ch in enumerate(channels_pretty):
        fallback = f"c{idx}"
        grouped_bar_plot(ch, fallback,
                         metric_key="integrated_intensity_um3",
                         ylabel="Integrated intensity (a.u.·µm³)",
                         out_png=f"ALLREGIONS_{safe_name(ch)}_integrated_intensity.png")
        grouped_bar_plot(ch, fallback,
                         metric_key="mean_intensity",
                         ylabel="Mean intensity (a.u.)",
                         out_png=f"ALLREGIONS_{safe_name(ch)}_mean_intensity.png")

if __name__ == "__main__":
    main()

