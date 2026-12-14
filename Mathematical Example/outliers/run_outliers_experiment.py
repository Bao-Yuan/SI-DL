"""Outlier robustness benchmark (N=500, 10% baseline Gaussian noise, 0%-10% outliers, 50 repeats).

Compares Standard SI-DL against Robust SI-DL (Tukey biweight IRLS as in Section III.C).
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

ROOT = Path(__file__).resolve().parent
CSV_DIR = ROOT / "csv"
CSV_DIR.mkdir(parents=True, exist_ok=True)

BASE_SEED = 42
N_SAMPLES = 500
NOISE_LEVEL = 0.10
OUTLIER_PERCENTS = (0, 2, 4, 6, 8, 10)
OUTLIER_SHIFT_RANGE = (2.0, 5.0)
N_REPEATS = 50
BANDWIDTH = 0.055
TUKEY_C = 4.685
TUKEY_ITERS = 5
TRUE_THETA_OVER_PI = 0.25

DE_MAXITER = 20
DE_POPSIZE = 8
DE_TOL = 1e-3

COLORS = {
    "Standard SI-DL": "#3268a8",
    "Robust SI-DL": "#d26b4f",
}


def _mirror_1d(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = float(u.min()), float(u.max())
    u_aug = np.concatenate([u, 2.0 * lo - u, 2.0 * hi - u])
    src = np.tile(np.arange(len(u)), 3)
    return u_aug, src


def _build_kernel_loo(u: np.ndarray, bw: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    std = float(np.std(u))
    if std <= 1e-12:
        raise ValueError("Zero variance in candidate coordinate.")
    u_aug, src = _mirror_1d(u)
    dist = np.abs(u[:, None] - u_aug[None, :]) / std
    n = len(u)
    mask = (src[None, :] != np.arange(n)[:, None]) & (dist <= 5.0 * bw)
    empty = ~mask.any(axis=1)
    if np.any(empty):
        for i in np.flatnonzero(empty):
            d_i = np.where(src != i, dist[i], np.inf)
            mask[i, np.argsort(d_i)[:8]] = True
    K = np.exp(-0.5 * (dist / bw) ** 2) * mask
    return K, mask, src, std


def sidl_plain_score(u: np.ndarray, y: np.ndarray, bw: float = BANDWIDTH) -> float:
    try:
        K, mask, src, _ = _build_kernel_loo(u, bw)
    except ValueError:
        return 0.0
    eps = np.finfo(float).eps
    wsum = K.sum(axis=1)
    under = wsum <= eps
    if np.any(under):
        K = K.copy()
        K[under] = mask[under]
        wsum = K.sum(axis=1)
    m = (K @ y[src]) / wsum
    yc = y - y.mean()
    mc = m - m.mean()
    denom = float(yc @ yc)
    if denom <= 1e-15:
        return 0.0
    return float(np.clip((yc @ mc) / denom, 0.0, 1.0))


def sidl_robust_fit(
    u: np.ndarray,
    y: np.ndarray,
    bw: float = BANDWIDTH,
    c: float = TUKEY_C,
    iters: int = TUKEY_ITERS,
) -> tuple[float, np.ndarray, np.ndarray]:
    try:
        K, mask, src, _ = _build_kernel_loo(u, bw)
    except ValueError:
        return 0.0, np.full_like(y, float(np.mean(y))), np.ones_like(y)
    n = len(u)
    y_aug = y[src]
    R = np.ones(n, dtype=float)
    eps = np.finfo(float).eps
    global_mad = 1.4826 * float(np.median(np.abs(y - np.median(y))))
    min_scale = max(global_mad * 0.02, 1e-8)

    m = np.empty_like(y)
    for _ in range(iters):
        W = K * R[src][None, :]
        wsum = W.sum(axis=1)
        under = wsum <= eps
        if np.any(under):
            W[under] = K[under]
            wsum = W.sum(axis=1)
            still = wsum <= eps
            if np.any(still):
                W[still] = mask[still]
                wsum = W.sum(axis=1)
        m = (W @ y_aug) / wsum
        r = y - m
        s = max(1.4826 * float(np.median(np.abs(r))), min_scale)
        z = r / (c * s)
        R = np.where(np.abs(z) < 1.0, (1.0 - z ** 2) ** 2, 0.0)
        if R.sum() <= eps:
            R = np.ones(n, dtype=float)
            break

    w = R / R.sum()
    y_bar = float(w @ y)
    m_bar = float(w @ m)
    yc = y - y_bar
    mc = m - m_bar
    var_w = float(w @ (yc ** 2))
    if var_w <= eps:
        return 0.0, m, R
    cov_w = float(w @ (yc * mc))
    score = float(np.clip(cov_w / var_w, 0.0, 1.0))
    return score, m, R


def _predict_grid(u: np.ndarray, y: np.ndarray, weights: np.ndarray, u_grid: np.ndarray, bw: float = BANDWIDTH) -> np.ndarray:
    std = float(np.std(u))
    u_aug, src = _mirror_1d(u)
    dist = np.abs(u_grid[:, None] - u_aug[None, :]) / std
    W = np.exp(-0.5 * (dist / bw) ** 2) * weights[src][None, :]
    wsum = W.sum(axis=1)
    under = wsum <= np.finfo(float).eps
    if np.any(under):
        W[under] = np.exp(-0.5 * (dist[under] / bw) ** 2)
        wsum = W.sum(axis=1)
    return (W @ y[src]) / wsum


def run_repeat(rep: int) -> list[dict]:
    seed = BASE_SEED + rep
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 5.0, size=N_SAMPLES)
    y_var = rng.uniform(0.0, 5.0, size=N_SAMPLES)
    u_clean = np.sin(x + y_var)
    noise_scale = NOISE_LEVEL * float(np.std(u_clean, ddof=0))
    u_base = u_clean + rng.normal(0.0, noise_scale, size=N_SAMPLES)

    max_outliers = int(round(N_SAMPLES * max(OUTLIER_PERCENTS) / 100.0))
    outlier_order = rng.choice(N_SAMPLES, size=max_outliers, replace=False)
    outlier_shifts = rng.choice([-1.0, 1.0], size=max_outliers) * rng.uniform(*OUTLIER_SHIFT_RANGE, size=max_outliers)

    records = []
    for pct in OUTLIER_PERCENTS:
        n_out = int(round(N_SAMPLES * pct / 100.0))
        u_obs = u_base.copy()
        if n_out > 0:
            u_obs[outlier_order[:n_out]] += outlier_shifts[:n_out]

        res_plain = differential_evolution(
            lambda p: 1.0 - sidl_plain_score(np.cos(float(p[0])) * x + np.sin(float(p[0])) * y_var, u_obs),
            bounds=[(0.0, np.pi)],
            maxiter=DE_MAXITER,
            popsize=DE_POPSIZE,
            tol=DE_TOL,
            seed=seed * 100 + pct + 1,
            polish=True,
            updating="immediate",
            workers=1,
        )
        res_robust = differential_evolution(
            lambda p: 1.0 - sidl_robust_fit(np.cos(float(p[0])) * x + np.sin(float(p[0])) * y_var, u_obs)[0],
            bounds=[(0.0, np.pi)],
            maxiter=DE_MAXITER,
            popsize=DE_POPSIZE,
            tol=DE_TOL,
            seed=seed * 100 + pct + 2,
            polish=True,
            updating="immediate",
            workers=1,
        )

        for method, res in [("Standard SI-DL", res_plain), ("Robust SI-DL", res_robust)]:
            th_over_pi = float(res.x[0]) / np.pi
            abs_err = abs(th_over_pi - TRUE_THETA_OVER_PI)
            records.append({
                "repeat": rep,
                "seed": seed,
                "outlier_percent": pct,
                "n_outliers": n_out,
                "method": method,
                "theta_over_pi": th_over_pi,
                "theta_abs_error": abs_err,
                "normalized_error": abs_err / TRUE_THETA_OVER_PI,
                "score": float(1.0 - res.fun),
                "objective_error": float(res.fun),
            })
    return records


def build_demo_data(demo_pct: int = 6, demo_seed: int = BASE_SEED) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rng = np.random.default_rng(demo_seed)
    x = rng.uniform(0.0, 5.0, size=N_SAMPLES)
    y_var = rng.uniform(0.0, 5.0, size=N_SAMPLES)
    u_clean = np.sin(x + y_var)
    u_obs = u_clean + rng.normal(0.0, NOISE_LEVEL * float(np.std(u_clean, ddof=0)), size=N_SAMPLES)
    n_out = int(round(N_SAMPLES * demo_pct / 100.0))
    out_idx = rng.choice(N_SAMPLES, size=n_out, replace=False)
    shifts = rng.choice([-1.0, 1.0], size=n_out) * rng.uniform(*OUTLIER_SHIFT_RANGE, size=n_out)
    u_obs[out_idx] += shifts
    is_out = np.zeros(N_SAMPLES, dtype=bool)
    is_out[out_idx] = True

    coord = x + y_var  # proportional to cos(pi/4)x + sin(pi/4)y
    score_plain = sidl_plain_score(coord, u_obs)
    score_robust, _, R = sidl_robust_fit(coord, u_obs)

    grid = np.linspace(float(coord.min()), float(coord.max()), 300)
    plain_curve = _predict_grid(coord, u_obs, np.ones(N_SAMPLES), grid)
    robust_curve = _predict_grid(coord, u_obs, R, grid)

    samples_df = pd.DataFrame({
        "x_plus_y": coord,
        "u_clean": u_clean,
        "u_observed": u_obs,
        "is_outlier": is_out,
        "tukey_weight": R,
    })
    grid_df = pd.DataFrame({
        "x_plus_y": grid,
        "u_true": np.sin(grid),
        "plain_mean": plain_curve,
        "robust_mean": robust_curve,
    })
    samples_df.to_csv(CSV_DIR / "demo_samples.csv", index=False)
    grid_df.to_csv(CSV_DIR / "demo_fit.csv", index=False)
    meta = {"demo_pct": demo_pct, "n_out": n_out, "score_plain": score_plain, "score_robust": score_robust}
    return samples_df, grid_df, meta


def _blend_rgb(fg_hex: str, bg_hex: str, alpha: float) -> str:
    fg = np.array([int(fg_hex[i:i+2], 16) for i in (1, 3, 5)], dtype=float)
    bg = np.array([int(bg_hex[i:i+2], 16) for i in (1, 3, 5)], dtype=float)
    out = np.round(alpha * fg + (1.0 - alpha) * bg).astype(int)
    return f"#{out[0]:02x}{out[1]:02x}{out[2]:02x}"


def plot_results(summary: pd.DataFrame, samples_df: pd.DataFrame, grid_df: pd.DataFrame, meta: dict) -> None:
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 14,
        "axes.linewidth": 1.15,
        "savefig.facecolor": "white",
    })

    band_alpha = 0.18
    grid_hex = "#e5e8eb"
    blue_fill = _blend_rgb(COLORS["Standard SI-DL"], "#ffffff", band_alpha)
    coral_fill = _blend_rgb(COLORS["Robust SI-DL"], "#ffffff", band_alpha)
    overlap_fill = _blend_rgb(COLORS["Robust SI-DL"], blue_fill, band_alpha)
    blue_grid = _blend_rgb(COLORS["Standard SI-DL"], grid_hex, band_alpha)
    coral_grid = _blend_rgb(COLORS["Robust SI-DL"], grid_hex, band_alpha)
    blue_edge = _blend_rgb(COLORS["Standard SI-DL"], "#ffffff", 0.42)
    coral_edge = _blend_rgb(COLORS["Robust SI-DL"], "#ffffff", 0.42)
    inlier_color = _blend_rgb("#9ab1cf", "#ffffff", 0.55)

    inliers = samples_df[~samples_df["is_outlier"]]
    outliers = samples_df[samples_df["is_outlier"]]
    grp_s = summary[summary["method"] == "Standard SI-DL"].sort_values("outlier_percent")
    grp_r = summary[summary["method"] == "Robust SI-DL"].sort_values("outlier_percent")
    xv = grp_s["outlier_percent"].to_numpy(float)
    s_q25, s_med, s_q75 = grp_s["error_q25"].to_numpy(float), grp_s["error_median"].to_numpy(float), grp_s["error_q75"].to_numpy(float)
    r_q25, r_med, r_q75 = grp_r["error_q25"].to_numpy(float), grp_r["error_median"].to_numpy(float), grp_r["error_q75"].to_numpy(float)

    for ext in ("png", "pdf", "eps"):
        is_eps = (ext == "eps")
        fig = plt.figure(figsize=(10.4, 4.05))
        gs = GridSpec(1, 2, figure=fig, width_ratios=[1.12, 1.0], wspace=0.22, left=0.065, right=0.99, top=0.92, bottom=0.15)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])

        # (a) Representative fit at theta = pi/4 with 6% outliers
        if is_eps:
            ax_a.scatter(inliers["x_plus_y"], inliers["u_observed"], s=16, color=inlier_color, edgecolors="none", zorder=2, label="Inliers")
        else:
            ax_a.scatter(inliers["x_plus_y"], inliers["u_observed"], s=16, color="#9ab1cf", alpha=0.55, edgecolors="none", zorder=2, label="Inliers")
        ax_a.scatter(outliers["x_plus_y"], outliers["u_observed"], s=48, color="#b83b38", marker="x", linewidths=1.6, zorder=3, label="Outliers")
        ax_a.plot(grid_df["x_plus_y"], grid_df["plain_mean"], color=COLORS["Standard SI-DL"], lw=2.3, zorder=4, label="Standard SI-DL")
        ax_a.plot(grid_df["x_plus_y"], grid_df["robust_mean"], color=COLORS["Robust SI-DL"], lw=2.4, zorder=5, label="Robust SI-DL")
        ax_a.set_xlim(0.0, 10.0)
        ax_a.set_ylim(-6.0, 6.7)
        ax_a.set_yticks([-6, -4, -2, 0, 2, 4, 6])
        ax_a.set_xlabel(r"$x+y$", fontsize=15.5, labelpad=3)
        ax_a.set_ylabel(r"$u$", fontsize=15.5, labelpad=2)
        ax_a.tick_params(labelsize=13.5)
        ax_a.grid(color=grid_hex, lw=0.6)
        ax_a.set_axisbelow(True)
        ax_a.legend(loc="upper left", ncol=2, frameon=False, fontsize=11.8, handlelength=1.6, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.3)
        ax_a.set_title("(a)", loc="left", fontsize=16, fontweight="bold", pad=5)

        # (b) Direction error vs outlier fraction (50 repeats)
        if not is_eps:
            ax_b.plot(xv, s_med, marker="o", ms=6.0, lw=2.3, color=COLORS["Standard SI-DL"], zorder=5, label="Standard SI-DL")
            ax_b.fill_between(xv, s_q25, s_q75, color=COLORS["Standard SI-DL"], alpha=band_alpha, zorder=3, label="Standard SI-DL 25%–75%")
            ax_b.plot(xv, r_med, marker="o", ms=6.0, lw=2.3, color=COLORS["Robust SI-DL"], zorder=6, label="Robust SI-DL")
            ax_b.fill_between(xv, r_q25, r_q75, color=COLORS["Robust SI-DL"], alpha=band_alpha, zorder=3, label="Robust SI-DL 25%–75%")
        else:
            # Pure-vector alpha simulation for EPS (PostScript lacks native alpha),
            # including pre-blended gridlines clipped inside each shaded band.
            poly_s = ax_b.fill_between(xv, s_q25, s_q75, facecolor=blue_fill, edgecolor=blue_edge, lw=0.7, zorder=2, label="Standard SI-DL 25%–75%")
            poly_r = ax_b.fill_between(xv, r_q25, r_q75, facecolor=coral_fill, edgecolor=coral_edge, lw=0.7, zorder=3, label="Robust SI-DL 25%–75%")
            xf = np.linspace(xv[0], xv[-1], 600)
            s_lo_f = np.exp(np.interp(xf, xv, np.log(s_q25)))
            s_hi_f = np.exp(np.interp(xf, xv, np.log(s_q75)))
            r_lo_f = np.exp(np.interp(xf, xv, np.log(r_q25)))
            r_hi_f = np.exp(np.interp(xf, xv, np.log(r_q75)))
            ov_lo = np.maximum(s_lo_f, r_lo_f)
            ov_hi = np.minimum(s_hi_f, r_hi_f)
            ax_b.fill_between(xf, ov_lo, ov_hi, where=(ov_hi > ov_lo), facecolor=overlap_fill, edgecolor="none", zorder=3.5)

            # Draw clipped blended gridlines inside the bands so gridlines shine through in EPS
            for poly, gcol, zg in [(poly_s, blue_grid, 2.5), (poly_r, coral_grid, 3.6)]:
                clip_path = poly.get_paths()[0]
                for gx in OUTLIER_PERCENTS:
                    ln = ax_b.axvline(gx, color=gcol, lw=0.6, zorder=zg)
                    ln.set_clip_path(clip_path, ax_b.transData)
                for gy in (1e-3, 1e-2, 1e-1):
                    ln = ax_b.axhline(gy, color=gcol, lw=0.6, zorder=zg)
                    ln.set_clip_path(clip_path, ax_b.transData)

            ax_b.plot(xv, s_q25, color=blue_edge, lw=0.7, zorder=4)
            ax_b.plot(xv, s_q75, color=blue_edge, lw=0.7, zorder=4)
            ax_b.plot(xv, r_q25, color=coral_edge, lw=0.7, zorder=4)
            ax_b.plot(xv, r_q75, color=coral_edge, lw=0.7, zorder=4)
            ax_b.plot(xv, s_med, marker="o", ms=6.0, lw=2.3, color=COLORS["Standard SI-DL"], zorder=5, label="Standard SI-DL")
            ax_b.plot(xv, r_med, marker="o", ms=6.0, lw=2.3, color=COLORS["Robust SI-DL"], zorder=6, label="Robust SI-DL")

        ax_b.set_yscale("log")
        ax_b.set_xlim(-0.4, 10.4)
        ax_b.set_ylim(8.0e-4, 2.6e-1)
        ax_b.set_xticks(OUTLIER_PERCENTS)
        ax_b.set_xlabel("Outlier Fraction (%)", fontsize=15.5, labelpad=3)
        ax_b.set_ylabel("Normalized Direction Error", fontsize=15.0, labelpad=3)
        ax_b.tick_params(labelsize=13.5)
        ax_b.grid(color=grid_hex, lw=0.6)
        ax_b.set_axisbelow(True)
        if not is_eps:
            ax_b.legend(loc="upper left", ncol=2, frameon=False, fontsize=10.6, handlelength=1.45, columnspacing=0.75, handletextpad=0.35, borderaxespad=0.3)
        else:
            handles, labels = ax_b.get_legend_handles_labels()
            order = [2, 0, 3, 1]
            ax_b.legend([handles[k] for k in order], [labels[k] for k in order], loc="upper left", ncol=2, frameon=False, fontsize=10.6, handlelength=1.45, columnspacing=0.75, handletextpad=0.35, borderaxespad=0.3)
        ax_b.set_title("(b)", loc="left", fontsize=16, fontweight="bold", pad=5)

        out = ROOT / f"outliers.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03)
        print(f"Saved: {out} ({out.stat().st_size // 1024} KB)")
        plt.close(fig)


def main() -> None:
    t0 = time.time()
    all_records: list[dict] = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for done, chunk in enumerate(pool.map(run_repeat, range(N_REPEATS)), start=1):
            all_records.extend(chunk)
            if done % 10 == 0 or done == N_REPEATS:
                print(f"Completed {done}/{N_REPEATS} repeats ({time.time() - t0:.1f}s)", flush=True)

    results = pd.DataFrame(all_records)
    results.to_csv(CSV_DIR / "results.csv", index=False)

    summary_rows = []
    for (method, pct), grp in results.groupby(["method", "outlier_percent"], sort=False):
        err = grp["normalized_error"].to_numpy(float)
        sc = grp["score"].to_numpy(float)
        summary_rows.append({
            "method": method,
            "outlier_percent": int(pct),
            "n_repeats": int(grp["repeat"].nunique()),
            "error_q25": float(np.quantile(err, 0.25)),
            "error_median": float(np.median(err)),
            "error_q75": float(np.quantile(err, 0.75)),
            "score_q25": float(np.quantile(sc, 0.25)),
            "score_median": float(np.median(sc)),
            "score_q75": float(np.quantile(sc, 0.75)),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(CSV_DIR / "summary.csv", index=False)
    print("\n=== Summary ===")
    print(summary.to_string(index=False), flush=True)

    samples_df, grid_df, meta = build_demo_data(demo_pct=6, demo_seed=BASE_SEED)
    print(f"\nDemo (6% outliers): Standard S={meta['score_plain']:.4f}, Robust S={meta['score_robust']:.4f}")
    plot_results(summary, samples_df, grid_df, meta)


if __name__ == "__main__":
    main()
