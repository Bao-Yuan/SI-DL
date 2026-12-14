"""Compare LOO Gaussian kernel (SI-DL), 5-fold CV kNN, and KRR (Bakarji et al. 2022) on u = sin(x+y)."""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor

ROOT = Path("/Users/baoyuan/Desktop/SI-DL")
sys.path.insert(0, str(ROOT / "SI-DL-main"))
import SI_DL

OUT_DIR = ROOT / "estimator_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def angle_err(th: float) -> float:
    d = abs((th - np.pi / 4.0 + np.pi / 2.0) % np.pi - np.pi / 2.0)
    return float(d / np.pi)


def score_gaussian_kernel(v: np.ndarray, y: np.ndarray, bw: float) -> float:
    return float(SI_DL.explained_variance_score(v.reshape(-1, 1), y, bandwidth=bw, boundary="mirror")["S_cov"])


def cv_select_knn_k(v: np.ndarray, y: np.ndarray, k_grid: list[int], cv: int = 5, seed: int = 42) -> int:
    """Select k for 1D kNN regression by 5-fold cross-validation."""
    vn = ((v - np.mean(v)) / (np.std(v) + 1e-12)).reshape(-1, 1)
    kf = KFold(n_splits=cv, shuffle=True, random_state=seed)
    splits = list(kf.split(vn))
    n_min_train = min(len(tr) for tr, _ in splits)
    valid_ks = [k for k in k_grid if k < n_min_train]
    best_k, best_mse = valid_ks[0], np.inf
    for k in valid_ks:
        se = 0.0
        for tr, va in splits:
            knn = KNeighborsRegressor(n_neighbors=k, algorithm="kd_tree")
            knn.fit(vn[tr], y[tr])
            pred = knn.predict(vn[va])
            se += float(np.sum((y[va] - pred) ** 2))
        mse = se / len(y)
        if mse < best_mse:
            best_mse, best_k = mse, k
    return best_k


def score_knn_loo(v: np.ndarray, y: np.ndarray, k: int) -> tuple[float, np.ndarray]:
    """Fast vectorized 1D LOO kNN regression using sorted array + sliding window."""
    order = np.argsort(v)
    vs = v[order]
    ys = y[order]
    n = len(vs)
    # Query k+1 nearest neighbors (excluding self) via KDTree on 1D sorted array
    knn = KNeighborsRegressor(n_neighbors=k + 1, algorithm="kd_tree")
    knn.fit(vs.reshape(-1, 1), ys)
    _, indices = knn.kneighbors(vs.reshape(-1, 1), n_neighbors=k + 1)
    # Drop self (first column is self because distance = 0)
    nn_idx = indices[:, 1:]
    m_hat_s = np.mean(ys[nn_idx], axis=1)
    yc = ys - np.mean(ys)
    sc = float(np.dot(yc, m_hat_s) / (np.dot(yc, yc) + 1e-12))
    m_hat = np.empty(n, dtype=float)
    m_hat[order] = m_hat_s
    return sc, m_hat


def score_krr_rbf(v: np.ndarray, y: np.ndarray, alpha: float = 1e-1, gamma: float = 10.0) -> tuple[float, np.ndarray]:
    vn = ((v - np.mean(v)) / (np.std(v) + 1e-12)).reshape(-1, 1)
    model = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma)
    model.fit(vn, y)
    pred = model.predict(vn)
    return float(1.0 - np.mean((y - pred) ** 2) / (np.var(y) + 1e-12)), pred


def main():
    ns = [50, 100, 200, 500, 1000, 2000, 5000]
    # Symmetric [0, pi/2] domain with 1-deg resolution; true theta = pi/4 is dead-center (index 45)
    thetas = np.linspace(0.0, np.pi / 2.0, 91)
    noise = 0.30
    bws = np.geomspace(0.01, 0.50, 25)
    k_grid = [3, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150]
    rows = []

    for n in ns:
        # Identical number of trials & seeds for all three methods at every N
        n_trials = 30 if n <= 1000 else (15 if n == 2000 else 5)
        errs = {"Gaussian kernel": [], "kNN": [], "KRR": []}
        cm_mses = {"Gaussian kernel": [], "kNN": [], "KRR": []}
        times = {"Gaussian kernel": [], "kNN": [], "KRR": []}
        chosen_h, chosen_k = [], []

        for s in range(n_trials):
            rng = np.random.default_rng(100 + s)
            X = rng.uniform(0.0, 5.0, size=(n, 2))
            u0 = np.sin(X[:, 0] + X[:, 1])
            y = u0 + noise * np.std(u0) * rng.standard_normal(n)
            v_true = X[:, 0] * np.cos(np.pi / 4.0) + X[:, 1] * np.sin(np.pi / 4.0)
            var_u0 = float(np.var(u0))

            # 5-fold CV for SI-DL bandwidth h*
            cv_res = SI_DL.cross_validated_explained_variance_score(
                v_true.reshape(-1, 1), y, bandwidths=bws, cv=5, random_state=42
            )
            bw = float(cv_res["bandwidth"])
            chosen_h.append(bw)

            # 5-fold CV for kNN k*
            k_opt = cv_select_knn_k(v_true, y, k_grid=k_grid, cv=5, seed=42)
            chosen_k.append(k_opt)

            gamma_krr = 0.5 / (bw ** 2)

            # Conditional-mean estimation MSE at true direction theta = pi/4
            res_g = SI_DL.explained_variance_score(v_true.reshape(-1, 1), y, bandwidth=bw, boundary="mirror")
            m_key = [k for k in res_g if "mean" in k or "m_hat" in k or "pred" in k][0]
            cm_mses["Gaussian kernel"].append(float(np.mean((res_g[m_key] - u0) ** 2) / var_u0))

            _, m_knn = score_knn_loo(v_true, y, k=k_opt)
            cm_mses["kNN"].append(float(np.mean((m_knn - u0) ** 2) / var_u0))

            # 1. Gaussian kernel (SI-DL)
            t0 = time.perf_counter()
            best_sc, best_th = -np.inf, thetas[0]
            for th in thetas:
                v = X[:, 0] * np.cos(th) + X[:, 1] * np.sin(th)
                sc = score_gaussian_kernel(v, y, bw)
                if sc > best_sc:
                    best_sc, best_th = sc, th
            times["Gaussian kernel"].append(time.perf_counter() - t0)
            errs["Gaussian kernel"].append(angle_err(best_th))

            # 2. LOO kNN (CV k*)
            t0 = time.perf_counter()
            best_sc, best_th = -np.inf, thetas[0]
            for th in thetas:
                v = X[:, 0] * np.cos(th) + X[:, 1] * np.sin(th)
                sc, _ = score_knn_loo(v, y, k=k_opt)
                if sc > best_sc:
                    best_sc, best_th = sc, th
            times["kNN"].append(time.perf_counter() - t0)
            errs["kNN"].append(angle_err(best_th))

            # 3. KRR (Bakarji et al. 2022)
            _, m_krr = score_krr_rbf(v_true, y, alpha=1e-1, gamma=gamma_krr)
            cm_mses["KRR"].append(float(np.mean((m_krr - u0) ** 2) / var_u0))
            t0 = time.perf_counter()
            best_sc, best_th = -np.inf, thetas[0]
            for th in thetas:
                v = X[:, 0] * np.cos(th) + X[:, 1] * np.sin(th)
                sc, _ = score_krr_rbf(v, y, alpha=1e-1, gamma=gamma_krr)
                if sc > best_sc:
                    best_sc, best_th = sc, th
            times["KRR"].append(time.perf_counter() - t0)
            errs["KRR"].append(angle_err(best_th))

        row = {
            "N": n,
            "h_med": float(np.median(chosen_h)),
            "k_med": float(np.median(chosen_k)),
        }
        for name in ("Gaussian kernel", "kNN", "KRR"):
            row[f"{name}_err_mean"] = float(np.mean(errs[name]))
            row[f"{name}_cm_mse"] = float(np.mean(cm_mses[name]))
            row[f"{name}_time_s"] = float(np.mean(times[name]))
        rows.append(row)
        print(
            f"N={n:4d} (h*={row['h_med']:.4f}, k*={row['k_med']:.0f}) | "
            f"Gauss: err={row['Gaussian kernel_err_mean']:.4f}, cmMSE={row['Gaussian kernel_cm_mse']:.4f}, t={row['Gaussian kernel_time_s']:.3f}s | "
            f"kNN: err={row['kNN_err_mean']:.4f}, cmMSE={row['kNN_cm_mse']:.4f}, t={row['kNN_time_s']:.3f}s | "
            f"KRR: err={row['KRR_err_mean']:.4f}, cmMSE={row['KRR_cm_mse']:.4f}, t={row['KRR_time_s']:.3f}s",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "estimator_comparison.csv", index=False)

    # 3-panel figure: (a) Direction error, (b) Conditional-mean MSE, (c) Time
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "axes.labelsize": 13.5,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "legend.fontsize": 10.5,
        "ps.fonttype": 42,
        "pdf.fonttype": 42,
    })
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.0), dpi=260)

    styles = [
        ("Gaussian kernel", "Gaussian kernel", "#d62728", "o", "-"),
        ("kNN", "KNN", "#1f77b4", "s", "--"),
        ("KRR", "KRR", "#2ca02c", "^", "-."),
    ]
    for key, label, col, mk, ls in styles:
        ax1.plot(df["N"], df[f"{key}_err_mean"], color=col, marker=mk, ls=ls, lw=1.7, ms=5.5, label=label)
        ax2.plot(df["N"], df[f"{key}_cm_mse"], color=col, marker=mk, ls=ls, lw=1.7, ms=5.5, label=label)
        ax3.plot(df["N"], df[f"{key}_time_s"], color=col, marker=mk, ls=ls, lw=1.7, ms=5.5, label=label)

    ax1.set_xscale("log")
    ax1.set_xlabel("Sample size $N$")
    ax1.set_ylabel(r"Mean direction error $|\hat{\theta}-\pi/4|/\pi$")
    ax1.grid(True, which="major", color="#e2e8f0", lw=0.6)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#d1d5db", framealpha=1.0, loc="upper right")
    ax1.text(-0.15, 1.03, "(a)", transform=ax1.transAxes, fontsize=15, fontweight="bold", va="bottom", ha="left")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Sample size $N$")
    ax2.set_ylabel(r"Conditional-mean norm. MSE")
    ax2.grid(True, which="major", color="#e2e8f0", lw=0.6)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#d1d5db", framealpha=1.0, loc="upper right")
    ax2.text(-0.15, 1.03, "(b)", transform=ax2.transAxes, fontsize=15, fontweight="bold", va="bottom", ha="left")

    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlabel("Sample size $N$")
    ax3.set_ylabel("Computational time per scan (s)")
    ax3.grid(True, which="major", color="#e2e8f0", lw=0.6)
    ax3.legend(frameon=True, facecolor="white", edgecolor="#d1d5db", framealpha=1.0, loc="upper left")
    ax3.text(-0.15, 1.03, "(c)", transform=ax3.transAxes, fontsize=15, fontweight="bold", va="bottom", ha="left")

    fig.tight_layout(w_pad=2.0)
    for ext in ("png", "pdf", "eps"):
        out = OUT_DIR / f"estimator_comparison.{ext}"
        fig.savefig(out, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved 3-panel figures in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
