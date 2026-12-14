from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from scipy.interpolate import griddata

WORK_DIR = Path(__file__).resolve().parent
CSV_DIR = WORK_DIR / "csv"
FIG_DIR = WORK_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

VARIABLE_LABELS = ["u", "rho", "D", "k_s", "mu"]


def main():
    generated = pd.read_csv(CSV_DIR / "data.csv")
    exponents = pd.read_csv(CSV_DIR / "exponents.csv")
    coarse_surface = pd.read_csv(CSV_DIR / "theta_surface.csv")
    diagonal_surface = pd.read_csv(CSV_DIR / "theta_diagonal.csv")

    best_omegas = []
    for pi_group in ("pi1", "pi2"):
        subset = exponents[
            exponents["method"].eq("SI-DL 2D DE best")
            & exponents["pi_group"].eq(pi_group)
        ]
        best_omegas.append([
            float(subset.loc[subset["variable"].eq(label), "normalized_exponent"].iloc[0])
            for label in VARIABLE_LABELS
        ])
    best_omegas = np.asarray(best_omegas, dtype=float)

    physical_inputs = generated[VARIABLE_LABELS].to_numpy(float)
    best_coordinates = np.sum(
        np.log(physical_inputs)[:, None, :] * best_omegas[None, :, :], axis=2
    )
    eta1, eta2 = best_coordinates.T
    cf = generated["Cf"].to_numpy(float)

    best_theta = np.asarray([
        np.arctan2(-omega[3], omega[0]) % np.pi for omega in best_omegas
    ])

    surface = pd.concat([
        coarse_surface[["theta1_over_pi", "theta2_over_pi", "S_cov"]],
        diagonal_surface[["theta1_over_pi", "theta2_over_pi", "S_cov"]],
    ], ignore_index=True)
    surface = surface[
        surface["S_cov"].notna()
        & surface["theta1_over_pi"].between(0.0, 1.0)
        & surface["theta2_over_pi"].between(0.0, 1.0)
    ].drop_duplicates(["theta1_over_pi", "theta2_over_pi"], keep="last")

    theta1 = surface["theta1_over_pi"].to_numpy(float)
    theta2 = surface["theta2_over_pi"].to_numpy(float)
    scov = surface["S_cov"].to_numpy(float)
    theta1_grid_plot, theta2_grid_plot = np.meshgrid(
        np.linspace(0.0, 1.0, 520), np.linspace(0.0, 1.0, 520)
    )
    scov_smooth = griddata(
        np.column_stack([theta1, theta2]),
        scov,
        (theta1_grid_plot, theta2_grid_plot),
        method="linear",
    )

    plt.rcParams.update({
        "font.size": 15,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.titlesize": 20,
        "axes.labelsize": 19,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 14,
        "ps.fonttype": 42,
        "pdf.fonttype": 42,
    })

    fig = plt.figure(figsize=(14.6, 6.2))

    # Left: 2D Sobol index landscape
    ax2d = fig.add_axes([0.068, 0.125, 0.390, 0.795])
    norm = Normalize(vmin=float(np.nanmin(scov)), vmax=float(np.nanmax(scov)))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")
    mesh = ax2d.imshow(
        np.ma.masked_invalid(scov_smooth),
        origin="lower",
        extent=[0, 1, 0, 1],
        cmap=cmap,
        norm=norm,
        interpolation="bicubic",
        aspect="auto",
        rasterized=True,
    )
    ax2d.plot(
        [0, 1], [0, 1],
        color="black", linewidth=1.6, linestyle="--",
        label=r"$\theta_1=\theta_2$",
    )
    ax2d.scatter(
        best_theta[0] / np.pi, best_theta[1] / np.pi,
        marker="*", s=190, c="#d62728", edgecolors="black",
        linewidths=0.8, label="SI-DL 2D best", zorder=4,
    )
    ax2d.scatter(
        0.0, 0.5,
        marker="s", s=82, c="#ffbf00", edgecolors="black",
        linewidths=0.8, label=r"Known $[Re,\, D/k_s]$", zorder=4,
    )
    ax2d.set(
        xlabel=r"$\theta_1/\pi$",
        ylabel=r"$\theta_2/\pi$",
        xlim=(-0.03, 1.03),
        ylim=(-0.03, 1.03),
    )
    ax2d.legend(frameon=True, loc="lower right", framealpha=0.92)

    cbar_ax = fig.add_axes([0.470, 0.125, 0.019, 0.795])
    cbar = fig.colorbar(mesh, cax=cbar_ax)
    cbar.set_label(r"$S_{\Pi_0}$", fontsize=19)

    # Right: 3D collapsed surface in learned (log Pi_1, log Pi_2, C_f)
    ax3d = fig.add_axes([0.525, 0.040, 0.425, 0.900], projection="3d")
    ax3d.scatter(
        eta1, eta2, cf,
        color="#123f6d", s=10, alpha=0.72, linewidths=0,
        depthshade=True, rasterized=True,
    )
    ax3d.set_xlabel(r"$\log(\Pi_1)$", labelpad=9)
    ax3d.set_ylabel(r"$\log(\Pi_2)$", labelpad=9)
    ax3d.set_zlabel(r"$C_f$", labelpad=8)
    ax3d.view_init(elev=26, azim=-52)
    ax3d.set_box_aspect((1.15, 1.0, 0.68))
    ax3d.grid(True, alpha=0.25)

    # Aligned bold panel labels (a) and (b) matching other figures
    fig.text(0.012, 0.935, "(a)", fontsize=21, fontweight="bold", va="bottom", ha="left")
    fig.text(0.550, 0.935, "(b)", fontsize=21, fontweight="bold", va="bottom", ha="left")

    for ext, dpi in (("png", 480), ("eps", 180), ("pdf", 300)):
        out = FIG_DIR / f"topview.{ext}"
        fig.savefig(out, dpi=dpi, facecolor="white")
        print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")

    plt.close(fig)


if __name__ == "__main__":
    main()
