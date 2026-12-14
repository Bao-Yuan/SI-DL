"""Combine model_error (a), sample_size (b), and noise (c) into one publication figure."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

errors = pd.read_csv(ROOT / "model_error/csv/errors.csv")
ss_summary = pd.read_csv(ROOT / "sample_size/csv/summary.csv")
noise_summary = pd.read_csv(ROOT / "noise/csv/summary.csv")

COLORS = {
    "MI-DL": "#3268a8",
    "SI-DL": "#d26b4f",
    "GPR": "#398267",
}

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 12.5,
    "axes.linewidth": 1.1,
    "savefig.facecolor": "white",
})

fig = plt.figure(figsize=(11.8, 5.1))
gs = GridSpec(
    2,
    2,
    figure=fig,
    width_ratios=[1.38, 1.0],
    height_ratios=[1.0, 1.0],
    wspace=0.22,
    hspace=0.50,
    left=0.068,
    right=0.985,
    top=0.925,
    bottom=0.125,
)

ax_a = fig.add_subplot(gs[:, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, 1])

# --- (a) Model error vs theta/pi ---
ax_a.plot(errors["theta_over_pi"], errors["mi_error"], lw=2.2, color=COLORS["MI-DL"], label="MI-DL")
ax_a.plot(errors["theta_over_pi"], errors["si_error"], lw=2.2, color=COLORS["SI-DL"], label="SI-DL")
ax_a.plot(errors["theta_over_pi"], errors["gpr_error"], lw=2.2, color=COLORS["GPR"], label="GPR")
ax_a.axvline(0.25, color="#222222", ls="--", lw=1.35, label="True direction")
ax_a.set_xlim(-0.02, 1.02)
ax_a.set_ylim(-0.04, 1.38)
ax_a.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
ax_a.set_xlabel(r"$\theta/\pi$", fontsize=14.5)
ax_a.set_ylabel("Normalized Model Error", fontsize=14)
ax_a.tick_params(axis="both", labelsize=12)
ax_a.grid(color="#e5e8eb", lw=0.6)
ax_a.set_axisbelow(True)
ax_a.legend(loc="lower right", frameon=False, fontsize=11.5, handlelength=1.8)
ax_a.set_title("(a)", loc="left", fontsize=14.5, fontweight="bold", pad=6)

# --- (b) Sample size effect ---
sample_sizes = sorted(ss_summary["n_samples"].unique())
ss_xticks = [30, 50, 100, 200, 300, 500, 1000]
for method in ["MI-DL", "SI-DL"]:
    grp = ss_summary[ss_summary["method"] == method].sort_values("n_samples")
    xv = grp["n_samples"].to_numpy(float)
    ax_b.plot(xv, grp["error_median"].to_numpy(float), marker="o", ms=5.0, lw=2.1, color=COLORS[method], label=method)
    ax_b.fill_between(
        xv,
        grp["error_q25"].to_numpy(float),
        grp["error_q75"].to_numpy(float),
        color=COLORS[method],
        alpha=0.18,
        label=f"{method} 25%–75%",
    )
ax_b.set_xscale("log")
ax_b.set_yscale("log")
ax_b.set_xlim(min(sample_sizes) * 0.90, max(sample_sizes) * 1.10)
ax_b.set_xticks(ss_xticks)
ax_b.set_xticklabels([str(v) for v in ss_xticks])
ax_b.set_xlabel("Number of Data Points", fontsize=12.5, labelpad=2)
ax_b.set_ylabel("Direction Error", fontsize=12)
ax_b.tick_params(axis="both", which="major", labelsize=11.5)
ax_b.grid(color="#e5e8eb", lw=0.6)
ax_b.set_axisbelow(True)
ax_b.legend(loc="upper right", ncol=2, frameon=False, fontsize=10.0, columnspacing=0.9, handlelength=1.6, handletextpad=0.45)
ax_b.set_title("(b)", loc="left", fontsize=14.5, fontweight="bold", pad=6)

# --- (c) Noise level effect ---
noise_levels = sorted(noise_summary["noise_percent"].unique())
for method in ["MI-DL", "SI-DL"]:
    grp = noise_summary[noise_summary["method"] == method].sort_values("noise_percent")
    xv = grp["noise_percent"].to_numpy(float)
    ax_c.plot(xv, grp["error_median"].to_numpy(float), marker="o", ms=5.0, lw=2.1, color=COLORS[method], label=method)
    ax_c.fill_between(
        xv,
        grp["error_q25"].to_numpy(float),
        grp["error_q75"].to_numpy(float),
        color=COLORS[method],
        alpha=0.18,
    )
ax_c.set_yscale("log")
ax_c.set_xlim(min(noise_levels) - 1.5, max(noise_levels) + 1.5)
ax_c.set_xticks(noise_levels)
ax_c.set_xlabel("Noise Level (%)", fontsize=12.5, labelpad=2)
ax_c.set_ylabel("Direction Error", fontsize=12)
ax_c.tick_params(axis="both", which="major", labelsize=11.5)
ax_c.grid(color="#e5e8eb", lw=0.6)
ax_c.set_axisbelow(True)
ax_c.set_title("(c)", loc="left", fontsize=14.5, fontweight="bold", pad=6)

for ext in ["png", "pdf"]:
    out = ROOT / f"combined_model_error_robustness.{ext}"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved: {out}")
plt.close(fig)
