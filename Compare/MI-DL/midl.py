"""
Mutual-information-based dimensional learning (MIDL).
This module implements the core pipeline described in: Zhang & He (2025).
"""

from __future__ import annotations

import numpy as np
import warnings
from scipy.linalg import null_space
from scipy.optimize import differential_evolution, minimize_scalar
from scipy.special import digamma
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  

###############################################
# Basis computation (Null space of D_in)
###############################################
def calc_basis(D_in, tol=1e-12):

    D_in = np.asarray(D_in, dtype=float)
    if D_in.ndim != 2:
        raise ValueError("D_in must be 2D.")
    # SVD
    U, S, Vt = np.linalg.svd(D_in)
    # rank
    r = np.sum(S > tol)
    # null space (columns of V corresponding to zero singular values)
    V = Vt.T
    null_space_cols = V[:, r:]   # shape: (m, k=n-r); basis vectors are columns
    basis_matrices = null_space_cols # shape: (m, k); 

    return basis_matrices, r


def _as_features(x):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if x.ndim != 2 or x.shape[1] < 1:
        raise ValueError("x must contain one or more dimensionless input variables.")
    if not np.all(np.isfinite(x)):
        raise ValueError("x contains NaN or infinite values.")
    return x


def _as_target(y):
    y = np.asarray(y, dtype=float).ravel()
    if y.size < 3:
        raise ValueError("y must contain at least three samples.")
    if not np.all(np.isfinite(y)):
        raise ValueError("y contains NaN or infinite values.")
    return y


def _knn_entropy_1d(y, n_neighbors, random_state):
    """Estimate scalar differential entropy with a Kozachenko-Leonenko estimator."""
    y = _as_target(y)
    k = min(int(n_neighbors), y.size - 1)
    if k < 1:
        raise ValueError("n_neighbors must be positive.")

    # Tiny jitter prevents repeated tabulated outputs from producing log(0).
    scale = max(float(np.std(y)), 1.0)
    rng = np.random.default_rng(random_state)
    y_jittered = y + rng.normal(0.0, scale * 1e-10, size=y.size)
    neighbors = NearestNeighbors(n_neighbors=k + 1).fit(y_jittered.reshape(-1, 1))
    distances = neighbors.kneighbors(y_jittered.reshape(-1, 1), return_distance=True)[0][:, -1]
    distances = np.maximum(distances, np.finfo(float).tiny)
    return float(digamma(y.size) - digamma(k) + np.log(2.0) + np.mean(np.log(distances)))


def _knn_mutual_information(x, y, n_neighbors, random_state):
    """Estimate joint I(X;Y) for continuous vector X and scalar Y with KSG-1."""
    x = _as_features(x)
    y = _as_target(y)
    n_samples = y.size
    k = min(int(n_neighbors), n_samples - 1)
    if k < 1:
        raise ValueError("n_neighbors must be positive.")

    # Standardization improves finite-sample neighborhoods without changing MI.
    x_scale = np.std(x, axis=0)
    x_scale[x_scale == 0.0] = 1.0
    y_scale = max(float(np.std(y)), np.finfo(float).eps)
    x_scaled = (x - np.mean(x, axis=0)) / x_scale
    y_scaled = ((y - np.mean(y)) / y_scale).reshape(-1, 1)

    rng = np.random.default_rng(random_state)
    x_scaled += rng.normal(0.0, 1e-10, size=x_scaled.shape)
    y_scaled += rng.normal(0.0, 1e-10, size=y_scaled.shape)

    if n_samples <= 5000:
        x_dist = np.max(np.abs(x_scaled[:, None, :] - x_scaled[None, :, :]), axis=2)
        y_dist = np.abs(y_scaled[:, None, 0] - y_scaled[None, :, 0])
        joint_dist = np.maximum(x_dist, y_dist)
        radii = np.partition(joint_dist, kth=k, axis=1)[:, k]
        radii = np.nextafter(radii, 0.0)
        nx = np.sum(x_dist <= radii[:, None], axis=1) - 1
        ny = np.sum(y_dist <= radii[:, None], axis=1) - 1
    else:
        joint = np.column_stack((x_scaled, y_scaled))
        joint_neighbors = NearestNeighbors(n_neighbors=k + 1, metric="chebyshev").fit(joint)
        radii = joint_neighbors.kneighbors(joint, return_distance=True)[0][:, -1]
        radii = np.nextafter(radii, 0.0)

        x_neighbors = NearestNeighbors(metric="chebyshev").fit(x_scaled)
        y_neighbors = NearestNeighbors(metric="chebyshev").fit(y_scaled)
        nx = np.array(
            [
                len(x_neighbors.radius_neighbors(x_scaled[i : i + 1], radius=radii[i], return_distance=False)[0]) - 1
                for i in range(n_samples)
            ]
        )
        ny = np.array(
            [
                len(y_neighbors.radius_neighbors(y_scaled[i : i + 1], radius=radii[i], return_distance=False)[0]) - 1
                for i in range(n_samples)
            ]
        )
    estimate = digamma(k) + digamma(n_samples) - np.mean(digamma(nx + 1) + digamma(ny + 1))
    return max(float(estimate), 0.0)


def _require_infomeasure():
    try:
        import infomeasure as im
    except ImportError as exc:
        raise ImportError(
            "Renyi estimation requires the 'infomeasure' package. "
            "Install it with `pip install infomeasure`."
        ) from exc
    return im


def _as_infomeasure_variable(values):
    values = _as_features(values)
    if values.shape[1] == 1:
        return values.ravel()
    return values


def _renyi_effective_k(k_neighbors, alpha):
    k = int(k_neighbors)
    alpha = float(alpha)
    if alpha > 1.0:
        k = max(k, int(np.ceil(alpha)) + 1)
    return k


def renyi_entropy(samples, alpha=1.0, k_neighbors=4):
    """Estimate continuous Renyi entropy H_alpha with infomeasure."""
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be positive.")

    im = _require_infomeasure()
    k_eff = _renyi_effective_k(k_neighbors, alpha)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        estimate = float(
            im.entropy(
                _as_infomeasure_variable(samples),
                approach="renyi",
                k=k_eff,
                alpha=alpha,
                base="e",
            )
        )
    if not np.isfinite(estimate):
        raise FloatingPointError("infomeasure returned a non-finite Renyi entropy estimate.")
    return estimate


def search_renyi_alpha(
    samples,
    alpha_interval=(1.0 / 3.0, 10.0),
    k_neighbors=4,
    xatol=1e-2,
):
    """Find the alpha in alpha_interval that maximizes Renyi entropy."""
    lo, hi = alpha_interval
    lo = float(lo)
    hi = float(hi)
    if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 < lo < hi):
        raise ValueError("alpha_interval must be a positive increasing pair.")

    def objective(alpha):
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                value = renyi_entropy(
                    samples,
                    alpha=alpha,
                    k_neighbors=k_neighbors,
                )
        except (FloatingPointError, ValueError, ZeroDivisionError):
            return np.inf
        if not np.isfinite(value):
            return np.inf
        return -value

    result = minimize_scalar(objective, bounds=(lo, hi), method="bounded", options={"xatol": xatol})
    candidates = []
    for alpha_candidate in (lo, hi):
        value = -objective(alpha_candidate)
        if np.isfinite(value):
            candidates.append((alpha_candidate, value))
    if result.success and np.isfinite(result.x) and np.isfinite(result.fun):
        candidates.append((float(result.x), -float(result.fun)))
    if not candidates:
        raise FloatingPointError("Renyi alpha search did not produce a finite entropy estimate.")

    alpha_best, entropy_best = max(candidates, key=lambda item: item[1])
    return {"alpha": float(alpha_best), "entropy": float(entropy_best)}


def _estimate_renyi_mutual_information_value(x, y, alpha, k_neighbors):
    im = _require_infomeasure()
    x = _as_features(x)
    y = _as_target(y)
    x_im = _as_infomeasure_variable(x)
    y_im = y.ravel()
    k_eff = _renyi_effective_k(k_neighbors, alpha)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        estimate = float(
            im.mutual_information(
                x_im,
                y_im,
                approach="renyi",
                k=k_eff,
                alpha=float(alpha),
                normalize=x.shape[1] == 1,
                base="e",
            )
        )
    if not np.isfinite(estimate):
        return 0.0
    return max(estimate, 0.0)


def search_renyi_alpha_for_mutual_information(
    x,
    y,
    alpha_interval=(1.0 / 3.0, 10.0),
    k_neighbors=4,
    xatol=1e-2,
):
    """Find the alpha in alpha_interval that maximizes Renyi mutual information."""
    x = _as_features(x)
    y = _as_target(y)
    if x.shape[0] != y.size:
        raise ValueError("Sample sizes do not match.")

    lo, hi = alpha_interval
    lo = float(lo)
    hi = float(hi)
    if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 < lo < hi):
        raise ValueError("alpha_interval must be a positive increasing pair.")
    k_search = max(int(k_neighbors), int(np.ceil(hi)) + 1)

    def objective(alpha):
        try:
            value = _estimate_renyi_mutual_information_value(
                x,
                y,
                alpha=alpha,
                k_neighbors=k_search,
            )
        except (FloatingPointError, ValueError, ZeroDivisionError):
            return np.inf
        if not np.isfinite(value):
            return np.inf
        return -value

    result = minimize_scalar(objective, bounds=(lo, hi), method="bounded", options={"xatol": xatol})
    candidates = []
    for alpha_candidate in (lo, hi):
        value = -objective(alpha_candidate)
        if np.isfinite(value):
            candidates.append((alpha_candidate, value))
    if result.success and np.isfinite(result.x) and np.isfinite(result.fun):
        candidates.append((float(result.x), -float(result.fun)))
    if not candidates:
        raise FloatingPointError("Renyi alpha search did not produce a finite mutual-information estimate.")

    alpha_best, mi_best = max(candidates, key=lambda item: item[1])
    return {
        "alpha": float(alpha_best),
        "renyi_mutual_information": float(mi_best),
        "k_neighbors": int(k_search),
    }


def renyi_mutual_information(
    x,
    y,
    alpha="auto",
    alpha_interval=(1.0 / 3.0, 10.0),
    k_neighbors=4,
    xatol=1e-2,
    return_details=False,
):
    """Estimate Renyi mutual information I_alpha(X;Y).

    If alpha="auto", alpha is searched in alpha_interval and the value with
    the largest Renyi mutual information is used.

    Entropy and mutual information are estimated by the external
    ``infomeasure`` Renyi estimators.
    """
    x = _as_features(x)
    y = _as_target(y)
    if x.shape[0] != y.size:
        raise ValueError("Sample sizes do not match.")

    joint = np.column_stack((x, y))
    searched_mi = None
    details_k_neighbors = k_neighbors
    if alpha == "auto":
        alpha_result = search_renyi_alpha_for_mutual_information(
            x,
            y,
            alpha_interval=alpha_interval,
            k_neighbors=k_neighbors,
            xatol=xatol,
        )
        alpha_value = alpha_result["alpha"]
        searched_mi = alpha_result["renyi_mutual_information"]
        details_k_neighbors = alpha_result["k_neighbors"]
        joint_entropy = renyi_entropy(
            joint,
            alpha=alpha_value,
            k_neighbors=details_k_neighbors,
        )
    else:
        alpha_value = float(alpha)
        joint_entropy = renyi_entropy(
            joint,
            alpha=alpha_value,
            k_neighbors=k_neighbors,
        )

    if searched_mi is None:
        estimate = _estimate_renyi_mutual_information_value(
            x,
            y,
            alpha=alpha_value,
            k_neighbors=k_neighbors,
        )
    else:
        estimate = searched_mi

    entropy_x = renyi_entropy(
        x,
        alpha=alpha_value,
        k_neighbors=details_k_neighbors,
    )
    entropy_y = renyi_entropy(
        y,
        alpha=alpha_value,
        k_neighbors=details_k_neighbors,
    )
    entropy_sum_score = max(float(entropy_x + entropy_y - joint_entropy), 0.0)

    details = {
        "renyi_mutual_information": estimate,
        "alpha": float(alpha_value),
        "entropy_x": float(entropy_x),
        "entropy_y": float(entropy_y),
        "joint_entropy": float(joint_entropy),
        "entropy_sum_score": float(entropy_sum_score),
    }
    if return_details:
        return details
    return estimate


def information_lower_bound(
    x,
    y,
    k_neighbors=6,
    random_state=42,
    use_renyi=False,
    renyi_alpha="auto",
):
    """Estimate the information-theoretic lower bound for squared prediction error.

    For dimensionless input vector X and scalar output Y, the bound is
    epsilon_LB = exp(2 * h(Y|X)) / (2*pi*e), using
    h(Y|X) = h(Y) - I(X;Y). Entropy and mutual information are estimated
    from samples by nearest-neighbor estimators.
    """
    x = _as_features(x)
    y = _as_target(y)
    if x.shape[0] != y.size:
        raise ValueError("Sample sizes do not match.")

    k = min(int(k_neighbors), y.size - 1)
    if k < 1:
        raise ValueError("k_neighbors must be positive.")
    if use_renyi:
        renyi_info = renyi_mutual_information(
            x,
            y,
            alpha=renyi_alpha,
            k_neighbors=k,
            return_details=True,
        )
        entropy_y = renyi_info["entropy_y"]
        mutual_information = renyi_info["renyi_mutual_information"]
    else:
        renyi_info = None
        entropy_y = _knn_entropy_1d(y, k, random_state)
        mutual_information = _knn_mutual_information(x, y, k, random_state)
    conditional_entropy = entropy_y - mutual_information
    epsilon_lb = float(np.exp(2.0 * conditional_entropy) / (2.0 * np.pi * np.e))
    result = {
        "epsilon_lb": epsilon_lb,
        "entropy_y": entropy_y,
        "mutual_information": mutual_information,
        "conditional_entropy": conditional_entropy,
    }
    if renyi_info is not None:
        result.update(
            {
                "renyi_alpha": renyi_info["alpha"],
                "renyi_entropy_x": renyi_info["entropy_x"],
                "renyi_joint_entropy": renyi_info["joint_entropy"],
                "renyi_entropy_sum_score": renyi_info["entropy_sum_score"],
            }
        )
    return result


def benchmark_surrogate_models(
    x,
    y,
    test_size=0.25,
    random_state=42,
    k_neighbors=6,
):
    """Compare normalized surrogate test MSE with the information lower bound.

    Errors are divided by Var(Y_train), making them dimensionless while
    avoiding information leakage from the held-out test targets. Raw squared
    errors are retained with ``_raw`` result keys.
    """
    x = _as_features(x)
    y = _as_target(y)
    if x.shape[0] != y.size:
        raise ValueError("Sample sizes do not match.")

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
    )
    bound = information_lower_bound(
        x_train,
        y_train,
        k_neighbors=k_neighbors,
        random_state=random_state,
    )
    error_scale = float(np.var(y_train))
    if not np.isfinite(error_scale) or error_scale <= np.finfo(float).eps:
        raise ValueError("Training target variance must be positive to normalize errors.")
    bound["epsilon_lb_raw"] = bound["epsilon_lb"]
    bound["epsilon_lb"] = bound["epsilon_lb_raw"] / error_scale
    bound["error_scale"] = error_scale

    gpr_kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-3, 1e3))
    gpr_kernel += WhiteKernel(1.0, (1e-8, 1e3))
    models = {
        "Gaussian Process Regression (GPR)": make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(
                kernel=gpr_kernel,
                alpha=1e-6,
                normalize_y=True,
                n_restarts_optimizer=1,
                random_state=random_state,
            ),
        ),
    }

    results = []
    predictions = {}
    for name, surrogate in models.items():
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            surrogate.fit(x_train, y_train)
            y_pred = surrogate.predict(x_test)
        if not np.all(np.isfinite(y_pred)):
            raise FloatingPointError(f"{name} generated non-finite predictions.")
        epsilon_f_raw = float(mean_squared_error(y_test, y_pred))
        epsilon_f = epsilon_f_raw / error_scale
        results.append(
            {
                "model": name,
                "epsilon_f_raw": epsilon_f_raw,
                "epsilon_f": epsilon_f,
                "eta_f": bound["epsilon_lb"] / epsilon_f,
            }
        )
        predictions[name] = y_pred

    return {
        "bound": bound,
        "results": results,
        "models": models,
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "predictions": predictions,
    }


class MIDL:
    """Mutual-Information-based Dimensional Learning.

    Steps:
    1) log transform independent dimensionless quantities
    2) sequentially optimize directions maximizing MI
    3) enforce orthogonality by searching in null-space complements
    4) infer dominant count by largest adjacent MI drop
    """

    def __init__(
        self,
        k_neighbors: int = 6,
        de_maxiter: int = 400,
        random_state: int = 42,
        eps_log: float = 1e-12,
        use_renyi: bool = False,
        renyi_alpha="auto",
        renyi_alpha_interval=(1.0 / 3.0, 10.0),
        renyi_alpha_xatol: float = 1e-2,
        mi_random_state: int | None = None,
    ) -> None:
        self.k_neighbors = k_neighbors
        self.de_maxiter = de_maxiter
        self.random_state = random_state
        self.mi_random_state = random_state if mi_random_state is None else mi_random_state
        self.eps_log = eps_log
        self.use_renyi = use_renyi
        self.renyi_alpha = renyi_alpha
        self.renyi_alpha_interval = renyi_alpha_interval
        self.renyi_alpha_xatol = renyi_alpha_xatol

    @staticmethod
    def _normalize(v):
        norm = np.linalg.norm(v)
        if norm < 1e-15:
            return v
        return v / norm

    def _estimate_mi(self, y, x1d, return_details=False):
        x_feature = x1d.reshape(-1, 1)
        if self.use_renyi:
            details = renyi_mutual_information(
                x_feature,
                y,
                alpha=self.renyi_alpha,
                alpha_interval=self.renyi_alpha_interval,
                k_neighbors=self.k_neighbors,
                xatol=self.renyi_alpha_xatol,
                return_details=True,
            )
            if return_details:
                return details
            return details["renyi_mutual_information"]

        mi = _knn_mutual_information(
            x_feature,
            y,
            n_neighbors=self.k_neighbors,
            random_state=self.mi_random_state,
        )
        if return_details:
            return {"mutual_information": float(mi)}
        return float(mi)

    def _optimize_direction_in_subspace(self, X, y, B):
        """Optimize w = B @ u with ||u|| = 1 to maximize I(y, Xw)."""

        d_sub = B.shape[1]

        def objective(u_raw):
            u = self._normalize(np.asarray(u_raw, dtype=float))
            w = B @ u
            xhat = np.empty(X.shape[0], dtype=float)
            for i in range(X.shape[0]):
                xhat[i] = np.dot(X[i, :], w)
            mi = self._estimate_mi(y, xhat)
            return -mi

        bounds = [(-1.0, 1.0)] * d_sub
        result = differential_evolution(
            objective,
            bounds=bounds,
            strategy="best1bin",
            maxiter=self.de_maxiter,
            popsize=10*d_sub,
            seed=self.random_state,
            polish=False,
            workers=1,
            updating="deferred",
        )
        u_best = self._normalize(result.x)
        w_best = self._normalize(B @ u_best)
        xhat_best = X @ w_best
        score_details = self._estimate_mi(y, xhat_best, return_details=True)
        if self.use_renyi:
            mi_best = score_details["renyi_mutual_information"]
        else:
            mi_best = score_details["mutual_information"]
        return w_best, mi_best, score_details

    def fit(self, Pi_independent, pi_dependent, threshold):
        """Fit MIDL model.

        Args:
            Pi_independent: shape (n_samples, n_features), each entry must be > 0.
            pi_dependent: shape (n_samples,), dependent dimensionless quantity.
        """

        Pi_independent = np.asarray(Pi_independent, dtype=float)
        pi_dependent = np.asarray(pi_dependent, dtype=float).ravel()

        if Pi_independent.ndim != 2:
            raise ValueError("Pi_independent must be 2D.")
        if pi_dependent.ndim != 1:
            raise ValueError("pi_dependent must be 1D.")
        if Pi_independent.shape[0] != pi_dependent.shape[0]:
            raise ValueError("Sample sizes do not match.")
        if np.any(Pi_independent <= 0.0):
            raise ValueError("All Pi_independent values must be > 0 for log transform.")

        n_features = Pi_independent.shape[1]

     # Log-transform of Pi (to linearize multiplicative relations)
        X = np.log(Pi_independent + self.eps_log)
        y = pi_dependent

        W_list = []   # List to store projection directions
        mi_list = []  # List to store mutual information values
        score_details_list = []
        dominant_q = n_features
        drop_ratios = None

        for s in range(n_features):

            # =====  Construct subspace =====
            if s == 0:
                # First direction: search in full space
                B = np.eye(n_features)
            else:
                # Subsequent directions: search in orthogonal complement
                D_s = np.column_stack(W_list)
                B = null_space(D_s.T)

                # If no remaining subspace, stop
                if B.shape[1] == 0:
                    break

            # ===== Optimize direction in subspace =====
            w_s, mi_s, score_details = self._optimize_direction_in_subspace(X, y, B)
            w_s = self._normalize(w_s)

            W_list.append(w_s)
            mi_list.append(mi_s)
            score_details_list.append(score_details)

            if self.use_renyi:
                print(f"[Step {s+1}] Renyi MI = {mi_s:.6f}, alpha = {score_details['alpha']:.6f}")
            else:
                print(f"[Step {s+1}] MI = {mi_s:.6f}")

            # ===== Early stopping based on MI drop =====
            if s >= 1:
                ratio = mi_list[-2] / (mi_list[-1] + 1e-12)
                print(f"   ratio = {ratio:.3f}")

                if ratio > threshold:
                    print(f"   >>> Early stopping triggered at step {s+1}")
                    dominant_q = s
                    drop_ratios = ratio
                    break

                dominant_q = s+1
                drop_ratios = None

        # ===== Step 5: Assemble results =====
        W = np.column_stack(W_list)
        mi_scores = np.array(mi_list)
        W = W[:, :dominant_q]
        mi_scores = mi_scores[:dominant_q]
        score_details_list = score_details_list[:dominant_q]

        # Low-dimensional representation in log-space
        xhat = np.zeros((X.shape[0], W.shape[1]))
        for i in range(X.shape[0]):
            xi = X[i, :]
            val = xi @ W
            xhat[i, :] = val

        # ===== Final output =====
        result = {
            "W": W,
            "mi_scores": mi_scores,
            "xhat": xhat,
            "dominant_q": dominant_q,
            "drop_ratios": drop_ratios,
        }
        if self.use_renyi:
            result.update(
                {
                    "renyi_alpha_scores": np.array([item["alpha"] for item in score_details_list]),
                    "renyi_entropy_x": np.array([item["entropy_x"] for item in score_details_list]),
                    "renyi_entropy_y": np.array([item["entropy_y"] for item in score_details_list]),
                    "renyi_joint_entropy": np.array([item["joint_entropy"] for item in score_details_list]),
                    "renyi_entropy_sum_score": np.array(
                        [item["entropy_sum_score"] for item in score_details_list]
                    ),
                }
            )
        return result

    @staticmethod
    def compose_new_pi(Pi_independent, W):
        """Compute transformed dimensionless quantities Pi_hat = exp(log(Pi) @ W)."""
        X = np.log(np.asarray(Pi_independent, dtype=float))
        xhat = np.zeros((X.shape[0], W.shape[1]))
        for i in range(X.shape[0]):
            xi = X[i, :]
            val = xi @ W
            xhat[i, :] = val
        return np.exp(xhat)

    @staticmethod
    def plot_component_vs_dependent(
        Pi_independent,
        pi_dependent,
        W,
        dominant_q: int = 1,
        component_index: int = 0,
        title=None,
        ax=None,
        ax3d=None,
        log_scale: bool = False, 
    ):
 
        Pi_independent = np.asarray(Pi_independent, dtype=float)
        pi_dependent = np.asarray(pi_dependent, dtype=float).ravel()
        W = np.asarray(W, dtype=float)

        if Pi_independent.ndim != 2:
            raise ValueError("Pi_independent must be 2D.")
        if pi_dependent.ndim != 1:
            raise ValueError("pi_dependent must be 1D after ravel().")
        if Pi_independent.shape[0] != pi_dependent.shape[0]:
            raise ValueError("Sample sizes do not match.")

        if W.shape[0] != Pi_independent.shape[1]:
            raise ValueError("W row dimension must match Pi_independent feature count.")
        if not (0 <= component_index < W.shape[1]):
            raise ValueError("component_index out of bounds for W.")
        if dominant_q < 1:
            raise ValueError("dominant_q must be >= 1.")

        Pi_hat = MIDL.compose_new_pi(Pi_independent, W)
        x = Pi_hat[:, component_index]
        y = pi_dependent

        if ax is None:
            _, ax = plt.subplots(figsize=(5.0, 4.0))

        ax.scatter(x, y, s=18, alpha=0.65)
        if log_scale:
            if np.any(x <= 0) or np.any(y <= 0):
                raise ValueError("Log scale requires positive data.")
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.set_xlabel(f"$\\hat{{\\pi}}_{{{component_index + 1}}}$")
        ax.set_ylabel("pi_dependent")
        if title is not None:
            ax.set_title(title)

        ax.grid(True, alpha=0.25)

        if dominant_q >= 2:
            if W.shape[1] < 2:
                raise ValueError("dominant_q >= 2 requires at least 2 columns in W.")

            pi1 = Pi_hat[:, 0]
            pi2 = Pi_hat[:, 1]
            z = pi_dependent

            if ax3d is None:
                fig3d = plt.figure(figsize=(6.0, 5.0))
                ax3d = fig3d.add_subplot(111, projection="3d")

            ax3d.scatter(pi1, pi2, z, s=18, alpha=0.65)
            ax3d.set_xlabel("$\\hat{\\pi}_{1}$")
            ax3d.set_ylabel("$\\hat{\\pi}_{2}$")
            ax3d.set_zlabel("pi_dependent")
            if title is not None:
                ax3d.set_title(f"{title} (3D)")

            return ax, ax3d

        return ax
