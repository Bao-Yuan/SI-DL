"""Minimalist publication-style bootstrap forest plot; regenerate from saved samples."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
COLS = ["etaP", "Vs", "rho", "cp", "Tl-T0", "r0", "alpha"]


def plot_results() -> None:
    t = pd.read_csv(ROOT / "csv/bootstrap_intervals.csv")
    s = pd.read_csv(ROOT / "csv/bootstrap_samples.csv")

    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 14,
            "axes.labelsize": 15,
            "xtick.labelsize": 13.5,
            "ytick.labelsize": 15,
            "savefig.facecolor": "white",
        }
    )

    labels = [r"$\eta P$", r"$V_s$", r"$\rho$", r"$c_p$", r"$\Delta T$", r"$r_0$", r"$\alpha$"]
    blue = "#1f6f9f"
    gold = "#d97706"
    ink = "#1e293b"

    fig, ax = plt.subplots(figsize=(7.2, 3.85), dpi=300)
    y = np.arange(len(COLS))

    # Minimal reference: only a faint x=0 dashed line
    ax.axvline(0.0, color="#cbd5e1", ls="--", lw=0.9, zorder=0)

    # Single combined errorbar entry: bootstrap median + 90% CI
    free = np.array([c != "r0" for c in COLS])
    xerr_lo = t["median"].to_numpy() - t["ci_lower"].to_numpy()
    xerr_hi = t["ci_upper"].to_numpy() - t["median"].to_numpy()
    ax.errorbar(
        t["median"].to_numpy()[free],
        y[free],
        xerr=[xerr_lo[free], xerr_hi[free]],
        fmt="o",
        color=blue,
        ecolor=blue,
        elinewidth=2.2,
        capsize=4,
        capthick=1.6,
        markersize=5.5,
        label="Bootstrap median & 90% CI",
        zorder=3,
    )

    ax.scatter(
        t["point_estimate"],
        y,
        marker="D",
        s=28,
        color=ink,
        label="SI-DL",
        zorder=4,
    )
    ax.scatter(
        t["known_ke_squared"],
        y,
        marker="x",
        s=64,
        linewidths=2.0,
        color=gold,
        label=r"Known $Ke^2$",
        zorder=5,
    )

    # Clean right-hand numeric column
    errors = s[COLS].std(ddof=1).to_numpy()
    x_text = 2.68
    for j, (est, se) in enumerate(zip(t["point_estimate"], errors)):
        txt = r"$-3$ (fixed)" if COLS[j] == "r0" else rf"${est:.3f} \pm {se:.3f}$"
        ax.text(x_text, j, txt, ha="left", va="center", fontsize=13.0, color=ink)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(len(COLS) - 0.45, -0.55)
    ax.set_xlim(-3.25, 4.15)
    ax.set_xticks([-3, -2, -1, 0, 1, 2])
    ax.set_xlabel("Exponent", labelpad=5)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(axis="y", length=0, pad=8)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.45, 1.02),
        ncol=3,
        frameon=False,
        fontsize=12.5,
        handletextpad=0.4,
        columnspacing=1.3,
    )

    fig.tight_layout()
    fig.savefig(ROOT / "figures/bootstrap_intervals.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(ROOT / "figures/bootstrap_intervals.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(ROOT / "figures/bootstrap_intervals.eps", format="eps", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Keep direction angle summary outputs updated too
    known = t["known_ke_squared"].to_numpy()
    w = t["point_estimate"].to_numpy()
    a = s[COLS].to_numpy()

    def angle(arr: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(arr)
        cosv = np.abs(np.sum(arr * known, axis=1)) / (np.linalg.norm(arr, axis=1) * np.linalg.norm(known))
        return np.degrees(np.arccos(np.clip(cosv, 0.0, 1.0)))

    angles = angle(a)
    point = float(angle(w)[0])
    lo, med, hi = np.percentile(angles, [5, 50, 95])
    pd.DataFrame({"replicate": s["replicate"], "angle_to_known_ke_degrees": angles}).to_csv(
        ROOT / "csv/bootstrap_direction_angles.csv", index=False
    )
    pd.DataFrame(
        [
            dict(
                point_angle_degrees=point,
                bootstrap_median_degrees=med,
                percentile_5_degrees=lo,
                percentile_95_degrees=hi,
                n=len(s),
            )
        ]
    ).to_csv(ROOT / "csv/bootstrap_direction_summary.csv", index=False)


if __name__ == "__main__":
    plot_results()
