"""Five additional SI-DL cases, with three equal panels above two centered panels."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, ScalarFormatter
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from Dixit.groups import pressure_groups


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


def wall_panel(ax):
    """Display the 192 observations in the learned SI-DL coordinate."""
    case = ROOT / "Dixit"
    shown = case / "results" / "selected_h01919"
    with np.load(shown / "predictions.npz") as p, np.load(case / "data" / "dixit_table_I.npz") as t:
        np.testing.assert_array_equal(t["X"], p["X"])
        np.testing.assert_array_equal(t["Y"], p["Y"])
        groups = pressure_groups(t["dataset"], t["beta"])
        pi, y = p["all192_SI_DL_pi"], p["Y"]
        report = json.loads((shown / "selection.json").read_text())
        lp = np.einsum("ij,j->i", np.log(t["X"]), report["exponents"])
        np.testing.assert_allclose(pi, np.exp(lp), rtol=1.e-12)
    assert len(y) == 192 and [len(g[0]) for g in groups] == [92, 69, 31]
    ax.set_xscale("log")
    ax.set_yscale("linear")
    for idx, name, color, marker in groups:
        ax.scatter(pi[idx], y[idx], color=color, marker=marker,
                   s=46 if marker == "^" else 36, edgecolors="white", linewidths=.45,
                   label=rf"{name}  ($n={len(idx)}$)", zorder=2)
    ax.set_ylim(.0185, .058)
    ax.set_yticks(np.arange(20, 56, 5) / 1000)
    ax.set_xlabel(r"SI-DL $\Pi_1$", labelpad=4)
    ax.set_ylabel(r"$u_\tau/U_\infty$", labelpad=4)
    set_sci_y(ax, -2)
    ax.yaxis.get_offset_text().set_fontsize(13.5)
    ticks = [3, 4, 5, 6, 8, 10, 12]
    ax.set_xticks(ticks, labels=[str(t) for t in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1",
              framealpha=1, handlelength=1.8, labelspacing=.26, borderpad=.38, handletextpad=.6)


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
            "legend.fontsize": 13.4,
            "ps.fonttype": 42,
            "pdf.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(16.4, 8.45), dpi=160)
    grid = fig.add_gridspec(2, 6, left=.054, right=.986, bottom=.093, top=.925,
                            wspace=.48, hspace=.45)
    axes = [fig.add_subplot(grid[row, start:start+2])
            for row, start in ((0,0), (0,2), (0,4), (1,1), (1,3))]
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(True, color="#e5e7eb", linewidth=.8)
    scatter_kw = dict(s=36, color="#408bc0", edgecolors="white", linewidths=0.4, label="data", zorder=2)

    # (a) Rayleigh problem
    ax = axes[0]
    ax.scatter(df_ray["SI-DL_log_pi1"], df_ray["u_over_U"], **scatter_kw)
    ax.set_xlabel(r"SI-DL $\log(\Pi_1)$", labelpad=4)
    ax.set_ylabel(r"$u/U$", labelpad=4)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=1.0)

    # (b) Blasius boundary layer
    ax = axes[1]
    ax.scatter(df_bla["SI-DL_log_pi1"], df_bla["u_over_U_noisy"], **scatter_kw)
    ax.set_xlabel(r"SI-DL $\log(\Pi_1)$", labelpad=4)
    ax.set_ylabel(r"$u/U$", labelpad=4)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=1.0)

    # (c) Rayleigh-Bénard convection (display x in raw Pi_1)
    ax = axes[2]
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

    # (d) MHD power generators (display x in raw Pi_1)
    ax = axes[3]
    mhd_pi = np.exp(mhd_x)
    ax.scatter(mhd_pi, mhd_y, **scatter_kw)
    gx = np.linspace(mhd_x.min(), mhd_x.max(), 320).reshape(-1, 1)
    ax.plot(np.exp(gx[:, 0]), mhd_model.predict(gx), color="#d62728", linewidth=2.6, label="GPR mean", zorder=3)
    ax.set_xlabel(r"SI-DL $\Pi_1$", labelpad=4)
    ax.set_ylabel(r"$u\rho l/\mu$", labelpad=4)
    set_sci_y(ax, 4)
    ax.yaxis.get_offset_text().set_fontsize(13.5)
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

    # (e) One representation for all 192 wall-friction observations
    wall_panel(axes[4])
    titles = ("Rayleigh problem", "Blasius boundary layer", "Rayleigh–Bénard convection",
              "MHD power generator", "Turbulent skin friction")
    for letter, title, ax in zip("abcde", titles, axes):
        ax.set_title(title, loc="center", fontsize=18.5, pad=16)
        ax.text(-.145, 1.06, f"({letter})", transform=ax.transAxes, fontsize=19,
                fontweight="bold", va="bottom", ha="left")
    fig.savefig(OUT_DIR / "Addition.png", dpi=260, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_DIR / "Addition.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_DIR / "Addition.eps", format="eps", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved five-panel Addition.png / .pdf / .eps")


if __name__ == "__main__":
    main()
