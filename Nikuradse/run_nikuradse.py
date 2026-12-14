"""Nikuradse (1933) rough-pipe experimental validation for SI-DL (log_pi space)."""
from __future__ import annotations

import shutil
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from scipy.interpolate import griddata

ROOT = Path("/Users/baoyuan/Desktop/SI-DL")
OUT_DIR = ROOT / "Nikuradse"
DATA_DIR = OUT_DIR / "data"
CSV_DIR = OUT_DIR / "csv"
FIG_DIR = OUT_DIR / "figures"

sys.path.insert(0, str(ROOT / "SI-DL-main"))
import SI_DL

SRC_CSV = Path("/Users/baoyuan/Desktop/student_handoff_20261202 2/data/primary/nikuradse_all.csv")
VARIABLE_LABELS = ["u", "rho", "D", "k_s", "mu"]
D_IN = np.array(
    [
        [1, -3, 1, 1, -1],
        [-1, 0, 0, 0, -1],
        [0, 1, 0, 0, 1],
    ],
    dtype=float,
)
BASIS = np.asarray(SI_DL.calc_basis(D_IN, 2), dtype=float)
SI_BANDWIDTH = 0.10
DE_SEEDS = [0, 42, 101]


def build_dimensional_inputs(df: pd.DataFrame, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct physically consistent dimensional variables [u, rho, D, k_s, mu] from (Re_D, k_s/D)."""
    rng = np.random.default_rng(seed)
    n = len(df)
    re = df["Re_D"].to_numpy(float)
    rr = df["eps_over_d"].to_numpy(float)
    rho = np.full(n, 998.0)
    mu = np.full(n, 1e-3)
    D = rng.uniform(0.025, 0.10, n)  # Nikuradse pipe diameters: 2.5 cm to 10 cm
    ks = rr * D
    u = re * mu / (rho * D)
    X = np.column_stack([u, rho, D, ks, mu])
    y = df["lambda_Darcy"].to_numpy(float)
    return X, y


def formula_from_exponents(omegas: np.ndarray, decimals: int = 4) -> str:
    lines = []
    for i, row in enumerate(np.atleast_2d(omegas), start=1):
        terms = [f"{lbl}^{val:.{decimals}f}" for lbl, val in zip(VARIABLE_LABELS, row) if abs(val) >= 5e-5]
        lines.append(f"pi{i}: " + " * ".join(terms))
    return "\n".join(lines)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    dst_csv = DATA_DIR / "nikuradse_all.csv"
    if not dst_csv.exists():
        shutil.copy2(SRC_CSV, dst_csv)

    df = pd.read_csv(dst_csv)
    X, y = build_dimensional_inputs(df, seed=42)
    print(f"Loaded Nikuradse experimental data: N={len(df)}, Re in [{df['Re_D'].min():.1f}, {df['Re_D'].max():.1f}]")

    # 1. Reference groups
    known_re = np.array([[1.0, 1.0, 1.0, 0.0, -1.0]])
    known_rr = np.array([[0.0, 0.0, -1.0, 1.0, 0.0]])
    known_2d = np.vstack([known_re, known_rr])

    summary_rows = []
    exponent_rows = []

    def add_row(method: str, c: int, omegas: np.ndarray, seed_val=np.nan):
        u = SI_DL.calc_log_pi_omega(omegas, X)
        sc = SI_DL.explained_variance_score(u, y, bandwidth=SI_BANDWIDTH, boundary="mirror")
        m_hat = np.asarray(sc["m_hat"], dtype=float)
        nrmse = float(np.sqrt(np.mean((y - m_hat) ** 2)) / np.std(y, ddof=0))
        summary_rows.append(
            {
                "method": method,
                "num_input": c,
                "seed": seed_val,
                "n_samples": len(y),
                "feature_space": "log_pi",
                "bandwidth": SI_BANDWIDTH,
                "S_cov": float(sc["S_cov"]),
                "sidl_error": float(1.0 - sc["S_cov"]),
                "nrmse": nrmse,
                "formula": formula_from_exponents(omegas),
            }
        )
        for pi_idx, row in enumerate(np.atleast_2d(omegas), start=1):
            for lbl, val in zip(VARIABLE_LABELS, row):
                exponent_rows.append(
                    {
                        "method": method,
                        "pi_group": f"pi{pi_idx}",
                        "variable": lbl,
                        "normalized_exponent": float(val),
                    }
                )
        return float(sc["S_cov"])

    add_row("Known Re", 1, known_re)
    add_row("Known k_s/D", 1, known_rr)
    add_row("Known [Re, k_s/D]", 2, known_2d)

    # 2. SI-DL 1D and 2D DE searches across 3 seeds
    best_by_c = {}
    for c in (1, 2):
        best_sc = -np.inf
        best_om = None
        best_seed = None
        for seed in DE_SEEDS:
            res = SI_DL.optimize_dimensionless_groups(
                X,
                y,
                BASIS,
                num_input=c,
                bandwidth=SI_BANDWIDTH,
                bounds=(-2.0, 2.0),
                maxiter=80,
                popsize=15,
                seed=seed,
                polish=True,
            )
            om = np.atleast_2d(res["input_coef"])
            sc_val = add_row(f"SI-DL {c}D DE seed{seed}", c, om, seed_val=seed)
            print(f"  SI-DL {c}D seed={seed}: S_cov={sc_val:.4f}")
            if sc_val > best_sc:
                best_sc = sc_val
                best_om = om
                best_seed = seed
        add_row(f"SI-DL {c}D DE best", c, best_om, seed_val=best_seed)
        best_by_c[c] = best_om

    summary = pd.DataFrame(summary_rows).sort_values(["num_input", "S_cov"], ascending=[True, False]).reset_index(drop=True)
    summary.to_csv(CSV_DIR / "summary.csv", index=False)
    pd.DataFrame(exponent_rows).to_csv(CSV_DIR / "exponents.csv", index=False)
    print("\n=== Nikuradse Summary ===")
    print(summary[["method", "num_input", "S_cov", "sidl_error", "nrmse", "formula"]].to_string(index=False))

    # 3. Compute 2D (theta1, theta2) Sobol-score landscape
    z_re = np.log(df["Re_D"].to_numpy(float))
    z_rr = np.log(1.0 / df["eps_over_d"].to_numpy(float))  # D / k_s
    theta_grid = np.linspace(0.0, np.pi, 51)
    surf_rows = []
    for t2 in theta_grid:
        for t1 in theta_grid:
            eta1 = np.cos(t1) * z_re + np.sin(t1) * z_rr
            eta2 = np.cos(t2) * z_re + np.sin(t2) * z_rr
            if abs(np.sin(t1 - t2)) < 1e-6:
                sc_val = float(SI_DL.explained_variance_score(eta1, y, bandwidth=SI_BANDWIDTH, boundary="mirror")["S_cov"])
            else:
                sc_val = float(
                    SI_DL.explained_variance_score(
                        np.column_stack([eta1, eta2]), y, bandwidth=SI_BANDWIDTH, boundary="mirror"
                    )["S_cov"]
                )
            surf_rows.append({"theta1_over_pi": t1 / np.pi, "theta2_over_pi": t2 / np.pi, "S_cov": sc_val})
    surf_df = pd.DataFrame(surf_rows)
    surf_df.to_csv(CSV_DIR / "theta_surface.csv", index=False)

    # 4. Plot 2-panel validation figure (matching Colebrook topview style)
    best_2d = best_by_c[2]
    best_theta = np.asarray([np.arctan2(-om[3], om[0]) % np.pi for om in best_2d])
    # Order so theta1 <= theta2 for cleaner display
    if best_theta[0] > best_theta[1]:
        best_2d = best_2d[[1, 0]]
        best_theta = best_theta[[1, 0]]

    eta_best = SI_DL.calc_log_pi_omega(best_2d, X)
    t1_arr = surf_df["theta1_over_pi"].to_numpy(float)
    t2_arr = surf_df["theta2_over_pi"].to_numpy(float)
    sc_arr = surf_df["S_cov"].to_numpy(float)
    g1, g2 = np.meshgrid(np.linspace(0.0, 1.0, 400), np.linspace(0.0, 1.0, 400))
    sc_smooth = griddata(np.column_stack([t1_arr, t2_arr]), sc_arr, (g1, g2), method="linear")

    plt.rcParams.update(
        {
            "font.size": 14,
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "axes.titlesize": 18,
            "axes.labelsize": 17,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 13,
        }
    )
    fig = plt.figure(figsize=(14.4, 5.8), dpi=280)
    ax2d = fig.add_axes([0.055, 0.115, 0.395, 0.82])
    norm = Normalize(vmin=float(np.nanmin(sc_arr)), vmax=float(np.nanmax(sc_arr)))
    cmap = plt.get_cmap("viridis").copy()
    mesh = ax2d.imshow(
        np.ma.masked_invalid(sc_smooth),
        origin="lower",
        extent=[0, 1, 0, 1],
        cmap=cmap,
        norm=norm,
        interpolation="bicubic",
        aspect="auto",
    )
    ax2d.plot([0, 1], [0, 1], color="black", lw=1.5, ls="--", label=r"$\theta_1=\theta_2$")
    ax2d.scatter(
        best_theta[0] / np.pi,
        best_theta[1] / np.pi,
        marker="*",
        s=190,
        c="#d62728",
        edgecolors="black",
        linewidths=0.8,
        label="SI-DL 2D best",
        zorder=5,
    )
    ax2d.scatter(
        0.0,
        0.5,
        marker="s",
        s=80,
        c="#ffbf00",
        edgecolors="black",
        linewidths=0.8,
        label=r"Known [$Re$, $D/k_s$]",
        zorder=4,
    )
    ax2d.set(xlabel=r"$\theta_1/\pi$", ylabel=r"$\theta_2/\pi$", xlim=(-0.03, 1.03), ylim=(-0.03, 1.03))
    ax2d.legend(frameon=True, loc="lower right")
    ax2d.text(-0.14, 1.03, r"$(a)$", transform=ax2d.transAxes, fontsize=20, va="bottom", ha="left")

    cbar_ax = fig.add_axes([0.462, 0.115, 0.020, 0.82])
    cbar = fig.colorbar(mesh, cax=cbar_ax)
    cbar.set_label("Sobol index", fontsize=16)

    ax3d = fig.add_axes([0.530, 0.045, 0.455, 0.90], projection="3d")
    unique_r = sorted(df["sigma_R_over_ks"].unique())
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    for r_val, col in zip(unique_r, palette):
        m = df["sigma_R_over_ks"].eq(r_val).to_numpy()
        ax3d.scatter(
            eta_best[m, 0],
            eta_best[m, 1],
            y[m],
            color=col,
            s=18,
            alpha=0.85,
            label=rf"$R/k_s={r_val:g}$",
            depthshade=True,
        )
    ax3d.set_xlabel(r"$\log(\Pi_1)$", labelpad=9)
    ax3d.set_ylabel(r"$\log(\Pi_2)$", labelpad=9)
    ax3d.set_zlabel(r"$\lambda$", labelpad=9)
    ax3d.view_init(elev=25, azim=-50)
    ax3d.set_box_aspect((1.15, 1.0, 0.68))
    ax3d.grid(True, alpha=0.25)
    ax3d.legend(loc="upper left", fontsize=10.5, frameon=True, ncol=2, bbox_to_anchor=(0.02, 0.98))
    fig.text(0.535, 0.955, r"$(b)$", fontsize=20, va="bottom", ha="left")

    fig.savefig(FIG_DIR / "nikuradse_validation.png", dpi=280, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / "nikuradse_validation.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / "nikuradse_validation.eps", format="eps", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
