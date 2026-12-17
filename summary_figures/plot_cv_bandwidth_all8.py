"""Plot 5-fold CV curves. Pass --with-dixit for the revised 8-case appendix."""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
ROOT = OUT_DIR.parent
sys.path.insert(0, str(ROOT / "SI-DL-main"))
import SI_DL


def main(with_dixit=False) -> None:
    bws = np.geomspace(0.01, 0.5, 25)

    # Load 1D benchmarks (all in log_pi space)
    def load_1d(name: str, ucol: str, ycol: str):
        df = pd.read_csv(ROOT / name / "csv" / "coordinates.csv")
        return df[ucol].to_numpy(float), df[ycol].to_numpy(float)

    u_kh, y_kh = load_1d("Keyhole", "SI-DL_log_pi1", "e_star")
    u_ra, y_ra = load_1d("Rayleigh", "SI-DL_log_pi1", "u_over_U")
    u_bl, y_bl = load_1d("Blasius", "SI-DL_log_pi1", "u_over_U_noisy")
    u_bn, y_bn = load_1d("Benard", "SI-DL_log_pi1", "Nu")
    u_mh, y_mh = load_1d("MHD", "SI-DL_log_pi1", "Y")

    # Colebrook-White (N=10000, 2D, log_pi, SI-DL 2D best at h=0.03)
    df_cb = pd.read_csv(ROOT / "Colebrook" / "csv" / "data.csv")
    X_cb = df_cb[["u", "rho", "D", "k_s", "mu"]].to_numpy(float)
    y_cb = df_cb["Cf"].to_numpy(float)
    cb_omegas = np.array(
        [
            [0.8723, 0.8723, 1.0000, -0.1277, -0.8723],
            [0.0033, 0.0033, 1.0000, -0.9967, -0.0033],
        ],
        dtype=float,
    )
    u_cb = SI_DL.calc_log_pi_omega(cb_omegas, X_cb)

    # Malkus waterwheel (N=10000, 2D, raw_pi, Table III SI-DL)
    df_mk = pd.read_csv(ROOT / "Malkus" / "csv" / "data.csv")
    mk_cols = ["r", "q_1", "I", "nu", "K", "g", "omega", "a_1", "b_1"]
    X_mk_all = df_mk[mk_cols].to_numpy(float)
    y_mk_all = df_mk["Pi0"].to_numpy(float)
    rng = np.random.default_rng(43)
    idx = np.sort(rng.choice(len(X_mk_all), size=min(10000, len(X_mk_all)), replace=False))
    X_mk, y_mk = X_mk_all[idx], y_mk_all[idx]
    mk_omegas = np.array(
        [
            [-0.031, 0.001, -0.502, 0.541, -1.000, -0.047, 0.552, -0.040, 0.000],
            [0.599, 0.003, -0.499, -0.089, -1.000, 0.578, -0.070, 0.583, 0.003],
        ],
        dtype=float,
    )
    u_mk = np.exp(SI_DL.calc_log_pi_omega(mk_omegas, X_mk))

    # Manuscript order:
    # Row 1 (main benchmarks): Keyhole, Colebrook-White, Malkus waterwheel
    # Row 2 (additional validation): Rayleigh, Blasius, Rayleigh-Bénard, MHD
    cases = [
        ("(a)", "Keyhole ($N=90$)", u_kh, y_kh, 42, None),
        ("(b)", "Colebrook-White ($N=10^4$, 2D)", u_cb, y_cb, 42, 0.03),
        ("(c)", "Malkus waterwheel ($N=10^4$, 2D)", u_mk, y_mk, 42, 0.10),
        ("(d)", "Rayleigh ($N=1000$)", u_ra, y_ra, 42, None),
        ("(e)", "Blasius ($N=784$)", u_bl, y_bl, 43, None),
        ("(f)", "Rayleigh-Bénard ($N=182$)", u_bn, y_bn, 42, None),
        ("(g)", "MHD ($N=483$)", u_mh, y_mh, 43, None),
    ]

    if with_dixit:
        folder = ROOT / "Dixit" / "results" / "selected_h01919"
        wall = json.loads((folder / "selection.json").read_text())
        with np.load(folder / "predictions.npz") as z:
            wall_u = np.einsum("ij,j->i", np.log(z["X"]), wall["exponents"])
            np.testing.assert_allclose(np.exp(wall_u), z["all192_SI_DL_pi"], rtol=1.e-12)
            cases.append(("(h)", "Turbulent skin friction ($N=192$)", wall_u, z["Y"], wall["cv_seed"], None))

    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "axes.titlesize": 13.5,
            "axes.labelsize": 13.0,
            "xtick.labelsize": 11.0,
            "ytick.labelsize": 11.0,
            "legend.fontsize": 10.5,
            "ps.fonttype": 42,
            "pdf.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(16.8 if with_dixit else 15.8, 6.9), dpi=260)
    gs = gridspec.GridSpec(2, 8, figure=fig, wspace=.82 if with_dixit else .66, hspace=.44)
    top = [0, 2, 4, 6] if with_dixit else [1, 3, 5]
    axes = [fig.add_subplot(gs[row, col:col+2])
            for row, starts in enumerate((top, [0, 2, 4, 6])) for col in starts]

    for i, (ax, (tag, title, u, y, seed, h_fixed)) in enumerate(zip(axes, cases)):
        vy = float(np.var(y))
        cv = SI_DL.cross_validate_bandwidth(u, y, bandwidths=bws, cv=5, random_state=seed)
        norm_mse = np.array([r["cv_mse"] / vy for r in cv["cv_results"]])
        idx_opt = int(np.argmin(norm_mse))
        h_opt = float(bws[idx_opt])

        if tag == "(h)":
            assert h_opt == wall["h"]
            np.testing.assert_allclose(norm_mse, [v["nmse"] for v in wall["cv_curve"]], atol=1.e-12)
        ax.plot(bws, norm_mse, "-o", color="#1f77b4", ms=2.6, lw=1.25)
        ax.scatter(
            [h_opt],
            [norm_mse[idx_opt]],
            s=28,
            color="#d62728",
            zorder=5,
            label=(rf"$h^* = {h_opt:.5f}$" if tag == "(h)" else rf"$h^* = {h_opt:.4f}$"),
        )
        ax.axvline(h_opt, color="#ef9a9a", ls="--", lw=0.85, zorder=2)
        if h_fixed is not None:
            ax.axvline(h_fixed, color="#9ca3af", ls=":", lw=1.0, zorder=2, label=rf"Fixed $h={h_fixed:g}$")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.0085, 0.58)
        ax.set_xlabel("Bandwidth $h$")
        if i in (0, len(top)):
            ax.set_ylabel("5-fold CV norm. MSE")
        ax.set_title(title, pad=8)
        ax.set_axisbelow(True)
        ax.grid(True, which="major", color="#e2e8f0", lw=0.55)
        ax.grid(True, which="minor", color="#f1f5f9", lw=0.35)
        ax.legend(
            loc="upper left",
            frameon=True,
            facecolor="white",
            edgecolor="#d1d5db",
            framealpha=1.0,
            handletextpad=0.45,
            borderpad=0.35,
        )
        ax.text(
            -0.16,
            1.05,
            tag,
            transform=ax.transAxes,
            fontsize=15.0,
            fontweight="bold",
            va="bottom",
            ha="left",
        )
        print(f"{tag} {title:34s}: h*={h_opt:.4f}, min_norm_cv_mse={norm_mse[idx_opt]:.3e}")

    stem = f"cv_bandwidth_all{len(cases)}"
    for ext in ("png", "pdf", "eps"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png / .pdf / .eps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-dixit", action="store_true")
    main(parser.parse_args().with_dixit)
