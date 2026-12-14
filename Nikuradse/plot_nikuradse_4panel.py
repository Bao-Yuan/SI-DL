"""Generate compact, publication-ready 2x2 Nikuradse (1933) validation figure (no subplot titles, large fonts, h=0.10):
(a) Nikuradse rough-pipe data (lambda vs Re) with smooth (k_s+ < 5) and fully rough (k_s+ > 70) regimes highlighted
(b) All regimes (N=436, c=2): 3D collapse in SI-DL (log Pi1, log Pi2, lambda)
(c) Hydraulically smooth (k_s+ < 5, N=53, c=1): 1D SI-DL -> Re
(d) Fully rough (k_s+ > 70, N=148, c=1): 1D SI-DL -> k_s/D
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/Users/baoyuan/Desktop/SI-DL")
NIK_DIR = ROOT / "Nikuradse"
DATA_DIR = NIK_DIR / "data"
CSV_DIR = NIK_DIR / "csv"
FIG_DIR = NIK_DIR / "figures"

sys.path.insert(0, str(ROOT / "SI-DL-main"))
import SI_DL

VARIABLE_LABELS = ["u", "rho", "D", "k_s", "mu"]
D_IN = np.array([[1, -3, 1, 1, -1], [-1, 0, 0, 0, -1], [0, 1, 0, 0, 1]], dtype=float)
BASIS = np.asarray(SI_DL.calc_basis(D_IN, 2), dtype=float)
SI_BANDWIDTH = 0.10


def build_X(df: pd.DataFrame, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(df)
    re = df["Re_D"].to_numpy(float)
    rr = df["eps_over_d"].to_numpy(float)
    rho = np.full(n, 998.0)
    mu = np.full(n, 1e-3)
    D = rng.uniform(0.025, 0.10, n)
    ks = rr * D
    u = re * mu / (rho * D)
    return np.column_stack([u, rho, D, ks, mu]), df["lambda_Darcy"].to_numpy(float)


def main() -> None:
    df_all = pd.read_csv(DATA_DIR / "nikuradse_all.csv")
    exp_df = pd.read_csv(CSV_DIR / "exponents.csv")

    X_all, y_all = build_X(df_all, seed=42)
    re_all = df_all["Re_D"].to_numpy(float)
    rr_all = df_all["eps_over_d"].to_numpy(float)
    ks_plus = rr_all * re_all * np.sqrt(y_all / 8.0)

    m_smooth = (re_all > 4000.0) & (ks_plus < 5.0)
    m_rough = (re_all > 4000.0) & (ks_plus > 70.0)
    m_other = ~(m_smooth | m_rough)

    df_s1, X_s1, y_s1 = df_all[m_smooth].reset_index(drop=True), X_all[m_smooth], y_all[m_smooth]
    df_s3, X_s3, y_s3 = df_all[m_rough].reset_index(drop=True), X_all[m_rough], y_all[m_rough]

    res_s1 = SI_DL.optimize_dimensionless_groups(
        X_s1, y_s1, BASIS, num_input=1, bandwidth=SI_BANDWIDTH, maxiter=60, popsize=10, seed=42, polish=True
    )
    om_s1 = res_s1["input_coef"][0]
    u_s1 = SI_DL.calc_log_pi_omega(om_s1, X_s1).ravel()
    sc_s1 = float(res_s1["score"]["S_cov"])

    res_s3 = SI_DL.optimize_dimensionless_groups(
        X_s3, y_s3, BASIS, num_input=1, bandwidth=SI_BANDWIDTH, maxiter=60, popsize=10, seed=42, polish=True
    )
    om_s3 = res_s3["input_coef"][0]
    u_s3 = SI_DL.calc_log_pi_omega(om_s3, X_s3).ravel()
    sc_s3 = float(res_s3["score"]["S_cov"])

    best_2d = []
    for g in ("pi1", "pi2"):
        sub = exp_df[(exp_df["method"] == "SI-DL 2D DE best") & (exp_df["pi_group"] == g)]
        best_2d.append([float(sub.loc[sub["variable"] == v, "normalized_exponent"].iloc[0]) for v in VARIABLE_LABELS])
    best_2d = np.asarray(best_2d, float)
    best_theta = np.asarray([np.arctan2(-om[3], om[0]) % np.pi for om in best_2d])
    if best_theta[0] > best_theta[1]:
        best_2d = best_2d[[1, 0]]
    eta_all = SI_DL.calc_log_pi_omega(best_2d, X_all)

    unique_r = sorted(df_all["sigma_R_over_ks"].unique())
    palette = {r: c for r, c in zip(unique_r, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"])}

    plt.rcParams.update({
        "font.size": 15,
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "axes.labelsize": 18,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 12.5,
    })

    fig = plt.figure(figsize=(12.4, 9.2), dpi=280)

    # (a) Top-left: Nikuradse rough-pipe data highlighting smooth & fully rough regimes
    ax_a = fig.add_axes([0.075, 0.565, 0.405, 0.40])
    for r_val in unique_r:
        m = df_all["sigma_R_over_ks"].eq(r_val).to_numpy()
        order = np.argsort(re_all[m])
        ax_a.plot(re_all[m][order], y_all[m][order], color="#cbd5e1", lw=1.1, zorder=1)

    ax_a.scatter(
        re_all[m_other], y_all[m_other],
        s=28, color="#94a3b8", alpha=0.65, edgecolors="white", lw=0.3,
        label="Laminar / trans.", zorder=2,
    )
    ax_a.scatter(
        re_all[m_smooth], y_all[m_smooth],
        s=46, color="#1f77b4", marker="o", edgecolors="white", lw=0.45,
        label=r"Smooth ($k_s^+ < 5$)", zorder=3,
    )
    ax_a.scatter(
        re_all[m_rough], y_all[m_rough],
        s=46, color="#d62728", marker="s", edgecolors="white", lw=0.45,
        label=r"Fully rough ($k_s^+ > 70$)", zorder=3,
    )
    ax_a.set_xscale("log")
    ax_a.set_xlabel(r"$Re$", labelpad=4)
    ax_a.set_ylabel(r"$\lambda$", labelpad=4)
    ax_a.grid(True, which="both", color="#e5e7eb", lw=0.7)
    ax_a.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=1.0, borderpad=0.35, handletextpad=0.4)
    ax_a.set_title("(a)", loc="left", fontsize=19, fontweight="bold", pad=6)

    # (b) Top-right: All regimes 3D surface collapse in SI-DL 2D coordinates
    ax_b = fig.add_axes([0.52, 0.525, 0.435, 0.455], projection="3d")
    for r_val in unique_r:
        m = df_all["sigma_R_over_ks"].eq(r_val).to_numpy()
        ax_b.scatter(eta_all[m, 0], eta_all[m, 1], y_all[m], color=palette[r_val], s=20, alpha=0.88,
                     label=rf"$R/k_s={r_val:g}$", depthshade=True)
    ax_b.set_xlabel(r"$\log(\Pi_1)$", labelpad=8)
    ax_b.set_ylabel(r"$\log(\Pi_2)$", labelpad=8)
    ax_b.set_zlabel(r"$\lambda$", labelpad=8)
    ax_b.view_init(elev=25, azim=-50)
    ax_b.set_box_aspect((1.15, 1.0, 0.68))
    ax_b.grid(True, alpha=0.25)
    ax_b.legend(loc="upper left", fontsize=11.0, frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=1.0,
                ncol=2, bbox_to_anchor=(0.06, 0.98), columnspacing=0.8, handletextpad=0.3, borderpad=0.3)
    # Align (b) horizontally with (a)'s title baseline and vertically with (d)'s left edge (x=0.565)
    fig.text(0.565, 0.973, "(b)", fontsize=19, fontweight="bold", va="bottom", ha="left")

    # (c) Bottom-left: Smooth regime (ks+ < 5) 1D collapse
    ax_c = fig.add_axes([0.075, 0.08, 0.405, 0.40])
    for r_val in unique_r:
        m = df_s1["sigma_R_over_ks"].eq(r_val).to_numpy()
        if np.any(m):
            ax_c.scatter(u_s1[m], y_s1[m], s=48, color=palette[r_val], edgecolors="white", lw=0.45, label=rf"$R/k_s={r_val:g}$")
    ax_c.set_xlabel(r"SI-DL $\log(\Pi_1)$", labelpad=4)
    ax_c.set_ylabel(r"$\lambda$", labelpad=4)
    ax_c.grid(True, color="#e5e7eb", lw=0.8)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=1.0,
                ncol=2, fontsize=11.5, columnspacing=0.8, handletextpad=0.3, borderpad=0.35)
    ax_c.text(0.04, 0.06, rf"$\Pi_1 \approx Re$" + "\n" + rf"$S_{{\Pi_0}} = {sc_s1:.4f}$",
              transform=ax_c.transAxes, ha="left", va="bottom", fontsize=14.5,
              bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#cbd5e1"})
    ax_c.set_title("(c)", loc="left", fontsize=19, fontweight="bold", pad=6)

    # (d) Bottom-right: Fully rough regime (ks+ > 70) 1D collapse
    ax_d = fig.add_axes([0.565, 0.08, 0.405, 0.40])
    for r_val in unique_r:
        m = df_s3["sigma_R_over_ks"].eq(r_val).to_numpy()
        if np.any(m):
            ax_d.scatter(u_s3[m], y_s3[m], s=48, color=palette[r_val], edgecolors="white", lw=0.45, label=rf"$R/k_s={r_val:g}$")
    ax_d.set_xlabel(r"SI-DL $\log(\Pi_1)$", labelpad=4)
    ax_d.set_ylabel(r"$\lambda$", labelpad=4)
    ax_d.grid(True, color="#e5e7eb", lw=0.8)
    ax_d.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=1.0,
                ncol=2, fontsize=11.5, columnspacing=0.8, handletextpad=0.3, borderpad=0.35)
    ax_d.text(0.96, 0.06, rf"$\Pi_1 \approx k_s/D$" + "\n" + rf"$S_{{\Pi_0}} = {sc_s3:.4f}$",
              transform=ax_d.transAxes, ha="right", va="bottom", fontsize=14.5,
              bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#cbd5e1"})
    ax_d.set_title("(d)", loc="left", fontsize=19, fontweight="bold", pad=6)

    fig.savefig(FIG_DIR / "nikuradse_4panel.png", dpi=280, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / "nikuradse_4panel.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / "nikuradse_4panel.eps", format="eps", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved compact 4-panel figure to {FIG_DIR / 'nikuradse_4panel.png'}")


if __name__ == "__main__":
    main()
