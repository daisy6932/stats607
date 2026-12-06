"""Plot reproduction results, estimator bias and label-design sensitivity."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", ".cache/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", str(Path(".cache").resolve()))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"storey_fixed": "#007A87", "bh_estimated": "#BD4D24", "bh_fixed": "#6750A4"}
LABELS = {
    "storey_fixed": "Storey: fixed region",
    "bh_estimated": "BH: estimated level",
    "bh_fixed": "BH: level 0.05",
}


def configure_plot_style():
    """Set compact typography and light horizontal guides for all four figures."""
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.alpha": 0.16,
        "figure.dpi": 140, "savefig.dpi": 200, "font.family": "DejaVu Sans",
    })


def plot_with_mc_intervals(axis, data, label, color, **kwargs):
    """Plot means and pointwise 95% Monte Carlo intervals from mean/mcse columns."""
    data = data.sort_values("pi0")
    axis.errorbar(
        data.pi0, data["mean"], yerr=1.96 * data.mcse, label=label,
        color=color, marker="o", markersize=3.5, capsize=2, linewidth=1.4, **kwargs,
    )


def independent_power_difference(summary):
    """Return iid minus fixed mean power and MCSE for independent design streams.

    Both input rows carry MCSEs of their means. Independence gives variance
    MCSE_iid**2 + MCSE_fixed**2 for the difference, without pairing replicates.
    """
    power = summary[(summary.metric == "power") & (summary.role != "boundary")]
    keys = ["pi0", "gamma", "method"]
    fixed = power[power["mode"] == "fixed"][keys + ["mean", "mcse"]]
    iid = power[power["mode"] == "iid"][keys + ["mean", "mcse"]]
    difference = iid.merge(fixed, on=keys, suffixes=("_iid", "_fixed"), validate="one_to_one")
    difference["mean"] = difference.mean_iid - difference.mean_fixed
    difference["mcse"] = np.hypot(difference.mcse_iid, difference.mcse_fixed)
    return difference


def save_figure(figure, axes, figure_dir, name, title, ylabel, caption):
    """Add one shared legend and axis labels, then save PNG and SVG versions."""
    handles, labels = axes[0].get_legend_handles_labels()
    if name == "estimator_diagnostics":
        right_handles, right_labels = axes[1].get_legend_handles_labels()
        handles, labels = handles + right_handles, labels + right_labels
    figure.suptitle(title, fontsize=12, y=0.98)
    figure.supxlabel("True null proportion (π₀)", fontsize=10, y=0.17)
    figure.supylabel(ylabel, fontsize=10, x=0.01)
    figure.subplots_adjust(left=0.09, right=0.99, bottom=0.29, top=0.84, wspace=0.24)
    figure.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.055),
        ncols=3 if len(labels) == 3 else 2, frameon=False, fontsize=9,
        columnspacing=1.5,
    )
    figure.text(0.09, 0.012, caption, fontsize=8, color="#444444")
    for extension in ("png", "svg"):
        path = figure_dir / f"{name}.{extension}"
        figure.savefig(path)
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(figure)


def make_figures(results_dir, reference_path):
    """Read the saved summary/reference tables and write four PNG/SVG figures."""
    configure_plot_style()
    figure_dir = results_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(results_dir / "summary.csv")
    diagnostics = pd.read_csv(results_dir / "diagnostics.csv")
    paper = pd.read_csv(reference_path)
    gammas = sorted(summary.gamma.unique(), reverse=True)
    replicates = int(pd.read_csv(results_dir / "design_matrix.csv").replicates.iloc[0])
    caption = f"m = 1000; λ = 0.5; {replicates:,} replicates. Bars: 95% Monte Carlo intervals."

    figure, axes = plt.subplots(1, 2, figsize=(9.8, 4), sharey=True)
    for axis, gamma in zip(axes, gammas):
        data = summary[(summary.role == "primary") & (summary.gamma == gamma)
                       & (summary.metric == "power")]
        for method in ("storey_fixed", "bh_estimated"):
            plot_with_mc_intervals(axis, data[data.method == method], LABELS[method], COLORS[method])
        original = paper[paper.gamma == gamma]
        axis.scatter(original.pi0, original.paper_storey_power, facecolors="none",
                     edgecolors=COLORS["storey_fixed"], marker="s", s=28, label="Storey: paper")
        axis.scatter(original.pi0, original.paper_bh_power, color=COLORS["bh_estimated"],
                     marker="x", s=25, label="BH: paper")
        axis.set(title=f"γ = {gamma:g}", ylim=(0, 0.41))
    save_figure(figure, axes, figure_dir, "power_comparison",
                "Power: reproduction and Storey (2002), Table 2", "Mean power", caption)

    figure, axes = plt.subplots(1, 2, figsize=(9.8, 4))
    # The null-fraction estimate shares its data and lambda across both gammas.
    null_bias = diagnostics[(diagnostics.role == "primary")
                            & (diagnostics.estimate == "pi0_hat")
                            & (diagnostics.gamma == gammas[0])]
    plot_with_mc_intervals(axes[0], null_bias, "Null fraction (shared across γ)", "#555555")
    for gamma, color in zip(gammas, ("#007A87", "#BD4D24")):
        fdr_bias = diagnostics[(diagnostics.role == "primary")
                               & (diagnostics.estimate == "fdr_hat")
                               & (diagnostics.gamma == gamma)]
        plot_with_mc_intervals(axes[1], fdr_bias, f"FDR: γ = {gamma:g}", color)
    for axis, title in zip(axes, ("Null-fraction estimate", "FDR estimate")):
        axis.axhline(0, color="#555555", linewidth=0.9, linestyle="--")
        axis.set_title(title)
    save_figure(figure, axes, figure_dir, "estimator_diagnostics",
                "Estimator bias under fixed null counts", "Mean estimate − truth", caption)

    figure, axes = plt.subplots(1, 2, figsize=(9.8, 4))
    for axis, gamma in zip(axes, gammas):
        data = summary[(summary.role == "primary") & (summary.gamma == gamma)
                       & (summary.metric == "fdp")]
        for method in COLORS:
            plot_with_mc_intervals(axis, data[data.method == method], LABELS[method], COLORS[method])
        axis.axhline(0.05, color="#777777", linewidth=1, linestyle="--", label="0.05 reference")
        axis.set_title(f"γ = {gamma:g}")
    save_figure(figure, axes, figure_dir, "empirical_fdr",
                "Observed false discovery rates", "Mean FDP", caption)

    difference = independent_power_difference(summary)
    shown = difference[difference.method.isin(["storey_fixed", "bh_estimated"])]
    limit = 1.15 * (shown["mean"].abs() + 1.96 * shown.mcse).max()
    figure, axes = plt.subplots(1, 2, figsize=(9.8, 4), sharey=True)
    for axis, gamma in zip(axes, gammas):
        for method in ("storey_fixed", "bh_estimated"):
            data = shown[(shown.gamma == gamma) & (shown.method == method)]
            plot_with_mc_intervals(axis, data, LABELS[method], COLORS[method])
        axis.axhline(0, color="#555555", linewidth=0.9, linestyle="--")
        axis.set(title=f"γ = {gamma:g}", ylim=(-limit, limit))
    save_figure(
        figure, axes, figure_dir, "label_sensitivity",
        "Effect of random rather than fixed null counts", "Power difference: iid − fixed",
        f"{replicates:,} replicates/design. Bars: 95% Monte Carlo intervals for independent streams.",
    )


def main():
    """Parse table locations and generate the four study figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results")
    parser.add_argument("--reference", default="results/reference/table2.csv")
    args = parser.parse_args()
    make_figures(Path(args.output), args.reference)
    print(f"Saved four PNG/SVG figures in {args.output}/figures")


if __name__ == "__main__":
    main()
