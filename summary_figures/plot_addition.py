"""Generate compact, large-font 2x2 Additional Validation Cases figure (Addition.png / .pdf / .eps)
matching the upright bold (a)-(d) style of Mathematical Example and Nikuradse figures.
"""
from __future__ import annotations

import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT_DIR = Path(__file__).resolve().parent
ROOT = OUT_DIR.parent


def fit_gpr(x: np.ndarray, y: np.ndarray, random_state: int, n_restarts: int = 8) -> tuple[object, float]:
    x2 = np.asarray(x, dtype=float).reshape(-1, 1)
    y1 = np.asarray(y, dtype=float).reshape(-1)
    tr, te = train_test_split(np.arange(y1.size), test_size=0.25, random_state=random_state)
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-3, 1e3)) + WhiteKernel(1.0, (1e-8, 1e3))
    model = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-8,
            normalize_y=True,
            n_restarts_optimizer=n_restarts,
            random_state=random_state,
        ),
    )
    model.fit(x2[tr], y1[tr])
    pred = model.predict(x2[te])
    mse_norm = float(mean_squared_error(y1[te], pred) / np.var(y1[tr], ddof=0))
    return model, mse_norm


def set_sci_y(ax, power: int) -> None:
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((power, power))
    ax.yaxis.set_major_formatter(fmt)


def set_sci_x(ax, power: int) -> None:
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((power, power))
    ax.xaxis.set_major_formatter(fmt)


def main() -> None:
    df_ray = pd.read_csv(ROOT / "Rayleigh" / "csv" / "coordinates.csv")
    df_bla = pd.read_csv(ROOT / "Blasius" / "csv" / "coordinates.csv")
    df_ben = pd.read_csv(ROOT / "Benard" / "csv" / "coordinates.csv")
    df_mhd = pd.read_csv(ROOT / "MHD" / "csv" / "coordinates.csv")

    ben_x = df_ben["SI-DL_log_pi1"].to_numpy(float)
    ben_y = df_ben["Nu"].to_numpy(float)
    ben_model, _ = fit_gpr(ben_x, ben_y, random_state=42, n_restarts=8)

    mhd_x = df_mhd["SI-DL_log_pi1"].to_numpy(float)
    mhd_y = df_mhd["Y"].to_numpy(float)
    mhd_model, _ = fit_gpr(mhd_x, mhd_y, random_state=42, n_restarts=5)

    ben_sum = pd.read_csv(ROOT / "Benard" / "csv" / "summary.csv")
    mhd_sum = pd.read_csv(ROOT / "MHD" / "csv" / "summary.csv")
    ben_mse_csv = float(ben_sum.loc[ben_sum["method"] == "SI-DL", "gpr_mse_normalized"].iloc[0])
    mhd_mse_csv = float(mhd_sum.loc[mhd_sum["method"] == "SI-DL", "gpr_mse_normalized"].iloc[0])

    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "axes.labelsize": 18,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "legend.fontsize": 14,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.8), dpi=260)
    scatter_kw = dict(s=36, color="#1f77b4", alpha=0.75, edgecolors="white", linewidths=0.4, label="data", zorder=2)

    # (a) Rayleigh problem
    ax = axes[0, 0]
    ax.scatter(df_ray["SI-DL_log_pi1"], df_ray["u_over_U"], **scatter_kw)
    ax.set_xlabel(r"SI-DL $\log(\Pi_1)$", labelpad=4)
    ax.set_ylabel(r"$u/U$", labelpad=4)
    ax.grid(True, color="#e5e7eb", linewidth=0.8)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=1.0)
    ax.set_title("Rayleigh problem", loc="center", fontsize=18.5, pad=10)
    ax.text(-0.13, 1.03, "(a)", transform=ax.transAxes, fontsize=19, fontweight="bold", va="bottom", ha="left")

    # (b) Blasius boundary layer
    ax = axes[0, 1]
    ax.scatter(df_bla["SI-DL_log_pi1"], df_bla["u_over_U_noisy"], **scatter_kw)
    ax.set_xlabel(r"SI-DL $\log(\Pi_1)$", labelpad=4)
    ax.set_ylabel(r"$u/U$", labelpad=4)
    ax.grid(True, color="#e5e7eb", linewidth=0.8)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=1.0)
    ax.set_title("Blasius boundary layer", loc="center", fontsize=18.5, pad=10)
    ax.text(-0.13, 1.03, "(b)", transform=ax.transAxes, fontsize=19, fontweight="bold", va="bottom", ha="left")

    # (c) Rayleigh-Bénard convection (display x in raw Pi_1)
    ax = axes[1, 0]
    ben_pi = np.exp(ben_x)
    ax.scatter(ben_pi, ben_y, **scatter_kw)
    gx = np.linspace(ben_x.min(), ben_x.max(), 320).reshape(-1, 1)
    ax.plot(np.exp(gx[:, 0]), ben_model.predict(gx), color="#d62728", linewidth=2.6, label="GPR mean", zorder=3)
    ax.set_xlabel(r"SI-DL $\Pi_1$", labelpad=4)
    ax.set_ylabel("Nu", labelpad=4)
    set_sci_x(ax, 3)
    set_sci_y(ax, 3)
    ax.yaxis.get_offset_text().set_fontsize(13.5)
    ax.xaxis.get_offset_text().set_fontsize(13.5)
    ax.grid(True, color="#e5e7eb", linewidth=0.8)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=1.0)
    ax.text(
        0.97,
        0.06,
        f"GPR norm. MSE = {ben_mse_csv:.4f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=14,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 1.0},
    )
    ax.set_title("Rayleigh-Bénard convection", loc="center", fontsize=18.5, pad=14)
    ax.text(-0.13, 1.04, "(c)", transform=ax.transAxes, fontsize=19, fontweight="bold", va="bottom", ha="left")

    # (d) MHD power generators (display x in raw Pi_1)
    ax = axes[1, 1]
    mhd_pi = np.exp(mhd_x)
    ax.scatter(mhd_pi, mhd_y, **scatter_kw)
    gx = np.linspace(mhd_x.min(), mhd_x.max(), 320).reshape(-1, 1)
    ax.plot(np.exp(gx[:, 0]), mhd_model.predict(gx), color="#d62728", linewidth=2.6, label="GPR mean", zorder=3)
    ax.set_xlabel(r"SI-DL $\Pi_1$", labelpad=4)
    ax.set_ylabel(r"$u\rho l/\mu$", labelpad=4)
    set_sci_y(ax, 4)
    ax.yaxis.get_offset_text().set_fontsize(13.5)
    ax.grid(True, color="#e5e7eb", linewidth=0.8)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=1.0)
    ax.text(
        0.97,
        0.06,
        f"GPR norm. MSE = {mhd_mse_csv:.4f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=14,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 1.0},
    )
    ax.set_title("MHD power generator", loc="center", fontsize=18.5, pad=14)
    ax.text(-0.13, 1.04, "(d)", transform=ax.transAxes, fontsize=19, fontweight="bold", va="bottom", ha="left")

    fig.tight_layout(w_pad=1.6, h_pad=1.6)
    fig.savefig(OUT_DIR / "Addition.png", dpi=260, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_DIR / "Addition.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_DIR / "Addition.eps", format="eps", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved compact Addition.png / .pdf / .eps")


if __name__ == "__main__":
    main()
