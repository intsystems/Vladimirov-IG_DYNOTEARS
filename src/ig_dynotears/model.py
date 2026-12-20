from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize

from ig_dynotears.acyclicity import acyclicity_constraint, acyclicity_gradient
from ig_dynotears.fisher import gaussian_edge_strength, gaussian_fisher_weights
from ig_dynotears.preprocessing import Standardizer, build_lagged_matrices

FloatArray = NDArray[np.float64]


@dataclass
class IGDynoTearsResult:
    """Fitted IG-DYNOTEARS parameters and diagnostic scores."""

    W: FloatArray
    B: FloatArray
    A: FloatArray
    intercept: FloatArray
    Gamma: FloatArray | None
    sigma2: FloatArray
    edge_strength_contemporaneous: FloatArray
    edge_strength_lagged: FloatArray
    summary_score: FloatArray
    summary_fisher_score: FloatArray
    diagnostics: dict[str, Any] = field(default_factory=dict)
    variable_names: list[str] | None = None
    edge_strength_contemporaneous_original_scale: FloatArray | None = None
    edge_strength_lagged_original_scale: FloatArray | None = None
    summary_fisher_score_original_scale: FloatArray | None = None

    def binary_summary_adj(self, threshold: float, use_fisher: bool = True) -> FloatArray:
        scores = self.summary_fisher_score if use_fisher else self.summary_score
        adj = (np.asarray(scores, dtype=float) > float(threshold)).astype(int)
        np.fill_diagonal(adj, 0)
        return adj

    def lagged_edge_frame(self, use_fisher: bool = True) -> pd.DataFrame:
        scores = self.edge_strength_lagged if use_fisher else np.abs(self.A)
        names = self.variable_names or [f"X{i}" for i in range(self.W.shape[0])]
        rows = []
        for lag_idx in range(scores.shape[0]):
            for i, source in enumerate(names):
                for j, target in enumerate(names):
                    rows.append(
                        {
                            "source": source,
                            "target": target,
                            "lag": lag_idx + 1,
                            "score": float(scores[lag_idx, i, j]),
                            "raw_weight": float(self.A[lag_idx, i, j]),
                        }
                    )
        return pd.DataFrame(rows)

    def summary_edge_frame(self, use_fisher: bool = True) -> pd.DataFrame:
        scores = self.summary_fisher_score if use_fisher else self.summary_score
        names = self.variable_names or [f"X{i}" for i in range(self.W.shape[0])]
        rows = []
        for i, source in enumerate(names):
            for j, target in enumerate(names):
                if i == j:
                    continue
                rows.append({"source": source, "target": target, "score": float(scores[i, j])})
        return pd.DataFrame(rows)


class IGDynoTears:
    """Information-Geometric DYNOTEARS estimator.

    This implementation is intentionally focused on the Gaussian v0 of IG-DYNOTEARS:
    continuous NOTEARS/DYNOTEARS optimization, Gaussian negative log-likelihood, Fisher-weighted
    sparsity and Fisher-scaled edge strength. It does not implement IG-DBN-CD.
    """

    def __init__(
        self,
        max_lag: int = 1,
        include_contemporaneous: bool = False,
        lambda_l1: float = 0.01,
        lambda_l2: float = 0.0,
        fisher_weighted: bool = True,
        two_stage_fisher: bool = False,
        standardize: bool = True,
        threshold: float = 0.05,
        h_tol: float = 1e-8,
        rho_init: float = 1.0,
        rho_multiplier: float = 10.0,
        h_decrease_threshold: float = 0.25,
        max_iter: int = 100,
        max_outer_iter: int = 10,
        optimizer_ftol: float = 1e-9,
        optimizer_gtol: float = 1e-6,
        eps: float = 1e-12,
        random_state: int | None = None,
        verbose: bool = False,
    ) -> None:
        self.max_lag = int(max_lag)
        self.include_contemporaneous = bool(include_contemporaneous)
        self.lambda_l1 = float(lambda_l1)
        self.lambda_l2 = float(lambda_l2)
        self.fisher_weighted = bool(fisher_weighted)
        self.two_stage_fisher = bool(two_stage_fisher)
        self.standardize = bool(standardize)
        self.threshold = float(threshold)
        self.h_tol = float(h_tol)
        self.rho_init = float(rho_init)
        self.rho_multiplier = float(rho_multiplier)
        self.h_decrease_threshold = float(h_decrease_threshold)
        self.max_iter = int(max_iter)
        self.max_outer_iter = int(max_outer_iter)
        self.optimizer_ftol = float(optimizer_ftol)
        self.optimizer_gtol = float(optimizer_gtol)
        self.eps = float(eps)
        self.random_state = random_state
        self.verbose = bool(verbose)

        self.standardizer_: Standardizer | None = None
        self.variable_names_: list[str] | None = None
        self.result_: IGDynoTearsResult | None = None
        self._fit_design_: dict[str, FloatArray | None] | None = None
        self._params_: FloatArray | None = None

        if self.max_lag < 1:
            raise ValueError("max_lag must be >= 1.")
        if self.lambda_l1 < 0 or self.lambda_l2 < 0:
            raise ValueError("regularization strengths must be nonnegative.")

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        del deep
        return {
            "max_lag": self.max_lag,
            "include_contemporaneous": self.include_contemporaneous,
            "lambda_l1": self.lambda_l1,
            "lambda_l2": self.lambda_l2,
            "fisher_weighted": self.fisher_weighted,
            "two_stage_fisher": self.two_stage_fisher,
            "standardize": self.standardize,
            "threshold": self.threshold,
            "h_tol": self.h_tol,
            "rho_init": self.rho_init,
            "rho_multiplier": self.rho_multiplier,
            "h_decrease_threshold": self.h_decrease_threshold,
            "max_iter": self.max_iter,
            "max_outer_iter": self.max_outer_iter,
            "optimizer_ftol": self.optimizer_ftol,
            "optimizer_gtol": self.optimizer_gtol,
            "eps": self.eps,
            "random_state": self.random_state,
            "verbose": self.verbose,
        }

    def set_params(self, **params: Any) -> "IGDynoTears":
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Unknown parameter: {key}")
            setattr(self, key, value)
        return self

    def fit(
        self,
        X: FloatArray,
        C: FloatArray | None = None,
        variable_names: list[str] | None = None,
    ) -> "IGDynoTears":
        """Fit IG-DYNOTEARS.

        Parameters
        ----------
        X:
            Shape ``(T,d)`` or ``(N,T,d)``. Multiple trajectories are windowed independently.
        C:
            Optional context/covariates aligned with current time slice.
        variable_names:
            Optional names used in output data frames.
        """
        X_arr = np.asarray(X, dtype=float)
        if np.isnan(X_arr).any():
            raise ValueError("X contains NaNs; impute or drop missing values before fitting.")
        if self.standardize:
            self.standardizer_ = Standardizer(eps=self.eps).fit(X_arr)
            X_fit = self.standardizer_.transform(X_arr)
        else:
            self.standardizer_ = None
            X_fit = X_arr.copy()

        X_cur, Y_lag, C_cur, metadata = build_lagged_matrices(X_fit, self.max_lag, C=C)
        d = X_cur.shape[1]
        if variable_names is None:
            self.variable_names_ = [f"X{i}" for i in range(d)]
        else:
            if len(variable_names) != d:
                raise ValueError("variable_names length must equal the number of variables in X.")
            self.variable_names_ = list(variable_names)

        sigma2 = np.ones(d, dtype=float)
        params, diag = self._fit_given_sigma2(X_cur, Y_lag, C_cur, sigma2, init=None)
        W, B, Gamma, intercept = self._unpack_params(params, d=d, q=0 if C_cur is None else C_cur.shape[1])
        sigma2 = self._estimate_sigma2(X_cur, Y_lag, C_cur, W, B, Gamma, intercept)

        if self.fisher_weighted and self.two_stage_fisher:
            params, diag2 = self._fit_given_sigma2(X_cur, Y_lag, C_cur, sigma2, init=params)
            W, B, Gamma, intercept = self._unpack_params(
                params, d=d, q=0 if C_cur is None else C_cur.shape[1]
            )
            sigma2 = self._estimate_sigma2(X_cur, Y_lag, C_cur, W, B, Gamma, intercept)
            diag = {**diag, "stage2": diag2}

        A = B.reshape(self.max_lag, d, d)
        es0, es_lag, summary_score, summary_fisher_score = gaussian_edge_strength(
            X_cur, Y_lag, W, B, sigma2, self.max_lag, eps=self.eps
        )
        (
            es0_original,
            es_lag_original,
            summary_fisher_score_original,
            sigma2_original,
        ) = self._original_scale_edge_strength(X_arr, C, W, B, sigma2)
        final_h = acyclicity_constraint(W) if self.include_contemporaneous else 0.0
        diag.update(
            {
                "final_h": float(final_h),
                "converged_acyclicity": bool(final_h <= self.h_tol or not self.include_contemporaneous),
                "n_samples": int(X_cur.shape[0]),
                "n_variables": int(d),
                "max_lag": int(self.max_lag),
                "fit_metadata": {
                    key: (value.tolist() if isinstance(value, np.ndarray) else value)
                    for key, value in metadata.items()
                },
                "standardized": bool(self.standardize),
                "sigma2_original_scale": sigma2_original.tolist(),
            }
        )
        if self.include_contemporaneous and d > 50:
            diag.setdefault("warnings", []).append(
                "Large contemporaneous matrix: scipy.linalg.expm can be expensive."
            )

        self._fit_design_ = {"X_cur": X_cur, "Y_lag": Y_lag, "C_cur": C_cur}
        self._params_ = params
        self.result_ = IGDynoTearsResult(
            W=W,
            B=B,
            A=A,
            intercept=intercept,
            Gamma=Gamma,
            sigma2=sigma2,
            edge_strength_contemporaneous=es0,
            edge_strength_lagged=es_lag,
            summary_score=summary_score,
            summary_fisher_score=summary_fisher_score,
            diagnostics=diag,
            variable_names=self.variable_names_,
            edge_strength_contemporaneous_original_scale=es0_original,
            edge_strength_lagged_original_scale=es_lag_original,
            summary_fisher_score_original_scale=summary_fisher_score_original,
        )
        return self

    def predict(self, X: FloatArray, C: FloatArray | None = None) -> FloatArray:
        if self.result_ is None:
            raise RuntimeError("fit must be called before predict.")
        X_arr = np.asarray(X, dtype=float)
        if self.standardizer_ is not None:
            X_arr = self.standardizer_.transform(X_arr)
        X_cur, Y_lag, C_cur, _ = build_lagged_matrices(X_arr, self.max_lag, C=C)
        pred = X_cur @ self.result_.W + Y_lag @ self.result_.B + self.result_.intercept
        if C_cur is not None and self.result_.Gamma is not None:
            pred = pred + C_cur @ self.result_.Gamma
        return pred

    def to_result(self) -> IGDynoTearsResult:
        if self.result_ is None:
            raise RuntimeError("fit must be called before to_result.")
        return self.result_

    def summary_scores(self, use_fisher: bool = True) -> FloatArray:
        result = self.to_result()
        return result.summary_fisher_score.copy() if use_fisher else result.summary_score.copy()

    def binary_summary_adj(self, threshold: float | None = None, use_fisher: bool = True) -> FloatArray:
        result = self.to_result()
        return result.binary_summary_adj(
            threshold=self.threshold if threshold is None else float(threshold), use_fisher=use_fisher
        )

    def edge_scores_frame(self, use_fisher: bool = True) -> pd.DataFrame:
        return self.to_result().lagged_edge_frame(use_fisher=use_fisher)

    def save_results(
        self,
        out_dir: str | Path,
        threshold: float | None = None,
        use_fisher: bool = True,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        result = self.to_result()
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        thr = self.threshold if threshold is None else float(threshold)
        np.savetxt(out / "W_contemporaneous.csv", result.W, delimiter=",")
        np.save(out / "A_lagged.npy", result.A)
        np.save(out / "edge_strength_lagged.npy", result.edge_strength_lagged)
        np.savetxt(out / "prediction_summary_score.csv", result.summary_score, delimiter=",")
        np.savetxt(out / "prediction_summary_fisher_score.csv", result.summary_fisher_score, delimiter=",")
        np.savetxt(
            out / "prediction_binary_adj.csv",
            result.binary_summary_adj(threshold=thr, use_fisher=use_fisher),
            delimiter=",",
            fmt="%d",
        )
        result.lagged_edge_frame(use_fisher=use_fisher).to_csv(out / "edge_scores_lagged.csv", index=False)
        result.summary_edge_frame(use_fisher=use_fisher).to_csv(out / "edge_scores_summary.csv", index=False)
        with (out / "diagnostics.json").open("w", encoding="utf-8") as f:
            json.dump(_json_safe(result.diagnostics), f, indent=2)
        with (out / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump(_json_safe(metrics or {}), f, indent=2)
        with (out / "config.json").open("w", encoding="utf-8") as f:
            json.dump(_json_safe(self.get_params()), f, indent=2)

    def _initial_params(self, d: int, q: int, init: FloatArray | None = None) -> FloatArray:
        n_w = d * d
        n_b = self.max_lag * d * d
        n_g = q * d
        total = 2 * n_w + 2 * n_b + n_g + d
        if init is not None:
            init_arr = np.asarray(init, dtype=float)
            if init_arr.shape == (total,):
                return init_arr.copy()
            warnings.warn("Ignoring init with incompatible shape.", RuntimeWarning, stacklevel=2)
        z0 = np.zeros(total, dtype=float)
        return z0

    def _bounds(self, d: int, q: int) -> list[tuple[float | None, float | None]]:
        n_w = d * d
        n_b = self.max_lag * d * d
        bounds: list[tuple[float | None, float | None]] = []
        for split in range(2):
            del split
            for idx in range(n_w):
                i = idx // d
                j = idx % d
                if i == j or not self.include_contemporaneous:
                    bounds.append((0.0, 0.0))
                else:
                    bounds.append((0.0, None))
        bounds.extend([(0.0, None)] * (2 * n_b))
        bounds.extend([(None, None)] * (q * d + d))
        return bounds

    def _unpack_params(
        self,
        z: FloatArray,
        d: int,
        q: int,
    ) -> tuple[FloatArray, FloatArray, FloatArray | None, FloatArray]:
        z = np.asarray(z, dtype=float)
        n_w = d * d
        n_b = self.max_lag * d * d
        pos = 0
        Wp = z[pos : pos + n_w].reshape(d, d)
        pos += n_w
        Wn = z[pos : pos + n_w].reshape(d, d)
        pos += n_w
        Bp = z[pos : pos + n_b].reshape(self.max_lag * d, d)
        pos += n_b
        Bn = z[pos : pos + n_b].reshape(self.max_lag * d, d)
        pos += n_b
        Gamma = None
        if q > 0:
            Gamma = z[pos : pos + q * d].reshape(q, d)
            pos += q * d
        intercept = z[pos : pos + d]
        W = Wp - Wn
        B = Bp - Bn
        np.fill_diagonal(W, 0.0)
        if not self.include_contemporaneous:
            W[...] = 0.0
        return W, B, Gamma, intercept

    def _objective_and_grad(
        self,
        z: FloatArray,
        X_cur: FloatArray,
        Y_lag: FloatArray,
        C_cur: FloatArray | None,
        sigma2: FloatArray,
        omega_w: FloatArray,
        omega_b: FloatArray,
        alpha: float,
        rho: float,
    ) -> tuple[float, FloatArray]:
        n, d = X_cur.shape
        q = 0 if C_cur is None else C_cur.shape[1]
        W, B, Gamma, intercept = self._unpack_params(z, d=d, q=q)
        pred = X_cur @ W + Y_lag @ B + intercept
        if C_cur is not None and Gamma is not None:
            pred = pred + C_cur @ Gamma
        R = X_cur - pred
        sigma2_safe = np.maximum(sigma2, self.eps)
        R_scaled = R / sigma2_safe[None, :]
        loss = 0.5 * float(np.sum(R * R_scaled)) / n

        grad_W = -(X_cur.T @ R_scaled) / n
        grad_B = -(Y_lag.T @ R_scaled) / n
        grad_Gamma = None if C_cur is None else -(C_cur.T @ R_scaled) / n
        grad_intercept = -np.sum(R_scaled, axis=0) / n

        # L2 penalty.
        l2_obj = 0.0
        if self.lambda_l2 > 0:
            l2_obj = 0.5 * self.lambda_l2 * (float(np.sum(W * W)) + float(np.sum(B * B)))
            grad_W = grad_W + self.lambda_l2 * W
            grad_B = grad_B + self.lambda_l2 * B

        # Augmented Lagrangian for acyclicity of contemporaneous W.
        h_val = 0.0
        acyc_obj = 0.0
        if self.include_contemporaneous:
            h_val = acyclicity_constraint(W)
            acyc_obj = float(alpha * h_val + 0.5 * rho * h_val * h_val)
            grad_W = grad_W + (alpha + rho * h_val) * acyclicity_gradient(W)

        # Exact L1 via variable splitting.
        n_w = d * d
        n_b = self.max_lag * d * d
        Wp = z[0:n_w].reshape(d, d)
        Wn = z[n_w : 2 * n_w].reshape(d, d)
        b_pos = 2 * n_w
        Bp = z[b_pos : b_pos + n_b].reshape(self.max_lag * d, d)
        Bn = z[b_pos + n_b : b_pos + 2 * n_b].reshape(self.max_lag * d, d)
        l1_obj = 0.0
        if self.lambda_l1 > 0:
            l1_obj = self.lambda_l1 * (
                float(np.sum(omega_w * (Wp + Wn))) + float(np.sum(omega_b * (Bp + Bn)))
            )
        obj = loss + l1_obj + l2_obj + acyc_obj

        grad = np.zeros_like(z)
        pos = 0
        grad[pos : pos + n_w] = (grad_W + self.lambda_l1 * omega_w).reshape(-1)
        pos += n_w
        grad[pos : pos + n_w] = (-grad_W + self.lambda_l1 * omega_w).reshape(-1)
        pos += n_w
        grad[pos : pos + n_b] = (grad_B + self.lambda_l1 * omega_b).reshape(-1)
        pos += n_b
        grad[pos : pos + n_b] = (-grad_B + self.lambda_l1 * omega_b).reshape(-1)
        pos += n_b
        if q > 0 and grad_Gamma is not None:
            grad[pos : pos + q * d] = grad_Gamma.reshape(-1)
            pos += q * d
        grad[pos : pos + d] = grad_intercept

        if not np.isfinite(obj) or not np.all(np.isfinite(grad)):
            raise FloatingPointError("Objective or gradient produced NaN/Inf.")
        return float(obj), grad

    def _fit_given_sigma2(
        self,
        X_cur: FloatArray,
        Y_lag: FloatArray,
        C_cur: FloatArray | None,
        sigma2: FloatArray,
        init: FloatArray | None,
    ) -> tuple[FloatArray, dict[str, Any]]:
        n, d = X_cur.shape
        q = 0 if C_cur is None else C_cur.shape[1]
        if self.fisher_weighted:
            omega_w, omega_b = gaussian_fisher_weights(X_cur, Y_lag, sigma2, eps=self.eps)
        else:
            omega_w = np.ones((d, d), dtype=float)
            np.fill_diagonal(omega_w, 0.0)
            omega_b = np.ones((self.max_lag * d, d), dtype=float)

        z = self._initial_params(d=d, q=q, init=init)
        bounds = self._bounds(d=d, q=q)
        alpha = 0.0
        rho = self.rho_init
        h_prev = np.inf
        history: list[dict[str, Any]] = []
        final_result = None

        outer_count = 1 if not self.include_contemporaneous else max(1, self.max_outer_iter)
        for outer in range(outer_count):
            def fun_and_jac(z_vec: FloatArray) -> tuple[float, FloatArray]:
                return self._objective_and_grad(
                    z_vec, X_cur, Y_lag, C_cur, sigma2, omega_w, omega_b, alpha, rho
                )

            final_result = minimize(
                fun_and_jac,
                z,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={
                    "maxiter": self.max_iter,
                    "ftol": self.optimizer_ftol,
                    "gtol": self.optimizer_gtol,
                    "maxls": 50,
                },
            )
            z = np.asarray(final_result.x, dtype=float)
            W, _, _, _ = self._unpack_params(z, d=d, q=q)
            h_val = acyclicity_constraint(W) if self.include_contemporaneous else 0.0
            history.append(
                {
                    "outer_iter": int(outer),
                    "objective": float(final_result.fun),
                    "h": float(h_val),
                    "rho": float(rho),
                    "alpha": float(alpha),
                    "success": bool(final_result.success),
                    "message": str(final_result.message),
                    "nit": int(getattr(final_result, "nit", 0)),
                }
            )
            if self.verbose:
                print(
                    f"[IGDynoTears] outer={outer} obj={final_result.fun:.6g} "
                    f"h={h_val:.3g} rho={rho:.3g} success={final_result.success}"
                )
            if not self.include_contemporaneous or h_val <= self.h_tol:
                break
            alpha = alpha + rho * h_val
            if h_val > self.h_decrease_threshold * h_prev:
                rho *= self.rho_multiplier
            h_prev = h_val

        if final_result is None:
            raise RuntimeError("Optimizer did not run.")
        diag = {
            "optimizer_success": bool(final_result.success),
            "optimizer_message": str(final_result.message),
            "objective": float(final_result.fun),
            "outer_history": history,
            "rho_final": float(rho),
            "alpha_final": float(alpha),
            "fisher_weighted": bool(self.fisher_weighted),
        }
        return z, diag

    def _estimate_sigma2(
        self,
        X_cur: FloatArray,
        Y_lag: FloatArray,
        C_cur: FloatArray | None,
        W: FloatArray,
        B: FloatArray,
        Gamma: FloatArray | None,
        intercept: FloatArray,
    ) -> FloatArray:
        pred = X_cur @ W + Y_lag @ B + intercept
        if C_cur is not None and Gamma is not None:
            pred = pred + C_cur @ Gamma
        R = X_cur - pred
        return np.maximum(np.mean(R * R, axis=0), self.eps)

    def _original_scale_edge_strength(
        self,
        X_original: FloatArray,
        C: FloatArray | None,
        W: FloatArray,
        B: FloatArray,
        sigma2: FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Compute Fisher edge strengths using original-scale covariates and variance."""
        X_cur_orig, Y_lag_orig, _, _ = build_lagged_matrices(X_original, self.max_lag, C=C)
        if self.standardizer_ is None:
            W_orig = W
            B_orig = B
            sigma2_orig = sigma2
        else:
            if self.standardizer_.scale_ is None:
                raise RuntimeError("standardizer scale is missing after fit.")
            scale = np.asarray(self.standardizer_.scale_, dtype=float)
            target_scale = scale[None, :]
            source_scale = scale[:, None]
            lag_source_scale = np.tile(scale, self.max_lag)[:, None]
            W_orig = W * (target_scale / source_scale)
            B_orig = B * (target_scale / lag_source_scale)
            sigma2_orig = np.maximum(sigma2 * scale * scale, self.eps)
        es0_orig, es_lag_orig, _, summary_fisher_orig = gaussian_edge_strength(
            X_cur_orig, Y_lag_orig, W_orig, B_orig, sigma2_orig, self.max_lag, eps=self.eps
        )
        return es0_orig, es_lag_orig, summary_fisher_orig, sigma2_orig


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    return value
