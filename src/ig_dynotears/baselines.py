from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge

from ig_dynotears.model import IGDynoTears
from ig_dynotears.preprocessing import build_lagged_matrices, fill_missing_causal

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class BaselineResult:
    method: str
    scores: FloatArray
    runtime_sec: float
    variable_names: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def edge_rows(self, case: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for i, source in enumerate(self.variable_names):
            for j, target in enumerate(self.variable_names):
                if i == j:
                    continue
                rows.append(
                    {
                        "case": case,
                        "method": self.method,
                        "source": source,
                        "target": target,
                        "score": float(self.scores[i, j]),
                        "runtime_sec": float(self.runtime_sec),
                    }
                )
        return rows


def _names(d: int, variable_names: list[str] | None) -> list[str]:
    if variable_names is not None:
        return list(variable_names)
    return [f"X{i}" for i in range(d)]


def _clean(X: FloatArray, missing_policy: str) -> FloatArray:
    return fill_missing_causal(np.asarray(X, dtype=float), policy=missing_policy)


def _zero_diagonal(scores: FloatArray) -> FloatArray:
    out = np.nan_to_num(np.asarray(scores, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(out, 0.0)
    return np.maximum(out, 0.0)


def ig_dynotears_scores(
    X: FloatArray,
    variable_names: list[str] | None = None,
    max_lag: int = 1,
    lambda_l1: float = 0.01,
    threshold: float = 0.05,
    include_contemporaneous: bool = False,
    use_fisher_score: bool = True,
    missing_policy: str = "ffill",
    max_iter: int = 100,
    max_outer_iter: int = 8,
    standardize: bool = True,
    two_stage_fisher: bool = False,
) -> BaselineResult:
    """Run the current IG-DYNOTEARS method with Fisher weighting enabled."""
    start = time.perf_counter()
    X_clean = _clean(X, missing_policy)
    model = IGDynoTears(
        max_lag=max_lag,
        include_contemporaneous=include_contemporaneous,
        lambda_l1=lambda_l1,
        fisher_weighted=True,
        two_stage_fisher=two_stage_fisher,
        standardize=standardize,
        threshold=threshold,
        max_iter=max_iter,
        max_outer_iter=max_outer_iter,
    ).fit(X_clean, variable_names=variable_names)
    result = model.to_result()
    scores = result.summary_fisher_score if use_fisher_score else result.summary_score
    runtime = time.perf_counter() - start
    return BaselineResult(
        method="ig_dynotears",
        scores=_zero_diagonal(scores),
        runtime_sec=runtime,
        variable_names=_names(scores.shape[0], variable_names),
        metadata={
            "lambda_l1": float(lambda_l1),
            "max_lag": int(max_lag),
            "standardize": bool(standardize),
            "two_stage_fisher": bool(two_stage_fisher),
        },
    )


def ig_dynotears_fisher_score(
    X: FloatArray,
    variable_names: list[str] | None = None,
    max_lag: int = 1,
    lambda_l1: float = 0.01,
    threshold: float = 0.05,
    include_contemporaneous: bool = False,
    missing_policy: str = "ffill",
    max_iter: int = 100,
    max_outer_iter: int = 8,
    standardize: bool = True,
    two_stage_fisher: bool = False,
) -> BaselineResult:
    result = ig_dynotears_scores(
        X,
        variable_names=variable_names,
        max_lag=max_lag,
        lambda_l1=lambda_l1,
        threshold=threshold,
        include_contemporaneous=include_contemporaneous,
        use_fisher_score=True,
        missing_policy=missing_policy,
        max_iter=max_iter,
        max_outer_iter=max_outer_iter,
        standardize=standardize,
        two_stage_fisher=two_stage_fisher,
    )
    return BaselineResult(
        method="ig_dynotears_fisher_score",
        scores=result.scores,
        runtime_sec=result.runtime_sec,
        variable_names=result.variable_names,
        metadata=result.metadata,
    )


def ig_dynotears_raw_score(
    X: FloatArray,
    variable_names: list[str] | None = None,
    max_lag: int = 1,
    lambda_l1: float = 0.01,
    threshold: float = 0.05,
    include_contemporaneous: bool = False,
    missing_policy: str = "ffill",
    max_iter: int = 100,
    max_outer_iter: int = 8,
    standardize: bool = True,
    two_stage_fisher: bool = False,
) -> BaselineResult:
    """IG-DYNOTEARS fit with Fisher-weighted penalty but raw coefficient score."""
    result = ig_dynotears_scores(
        X,
        variable_names=variable_names,
        max_lag=max_lag,
        lambda_l1=lambda_l1,
        threshold=threshold,
        include_contemporaneous=include_contemporaneous,
        use_fisher_score=False,
        missing_policy=missing_policy,
        max_iter=max_iter,
        max_outer_iter=max_outer_iter,
        standardize=standardize,
        two_stage_fisher=two_stage_fisher,
    )
    return BaselineResult(
        method="ig_dynotears_raw_score",
        scores=result.scores,
        runtime_sec=result.runtime_sec,
        variable_names=result.variable_names,
        metadata={**result.metadata, "score_type": "raw_coefficient"},
    )


def ig_dynotears_fisher_score_original_scale(
    X: FloatArray,
    variable_names: list[str] | None = None,
    max_lag: int = 1,
    lambda_l1: float = 0.01,
    threshold: float = 0.05,
    include_contemporaneous: bool = False,
    missing_policy: str = "ffill",
    max_iter: int = 100,
    max_outer_iter: int = 8,
    standardize: bool = True,
    two_stage_fisher: bool = False,
) -> BaselineResult:
    """IG-DYNOTEARS Fisher edge strength evaluated in original data units."""
    start = time.perf_counter()
    X_clean = _clean(X, missing_policy)
    model = IGDynoTears(
        max_lag=max_lag,
        include_contemporaneous=include_contemporaneous,
        lambda_l1=lambda_l1,
        fisher_weighted=True,
        two_stage_fisher=two_stage_fisher,
        standardize=standardize,
        threshold=threshold,
        max_iter=max_iter,
        max_outer_iter=max_outer_iter,
    ).fit(X_clean, variable_names=variable_names)
    fitted = model.to_result()
    scores = fitted.summary_fisher_score_original_scale
    if scores is None:
        scores = fitted.summary_fisher_score
    runtime = time.perf_counter() - start
    return BaselineResult(
        method="ig_dynotears_fisher_score_original_scale",
        scores=_zero_diagonal(scores),
        runtime_sec=runtime,
        variable_names=_names(scores.shape[0], variable_names),
        metadata={
            "lambda_l1": float(lambda_l1),
            "max_lag": int(max_lag),
            "standardize": bool(standardize),
            "two_stage_fisher": bool(two_stage_fisher),
            "score_scale": "original",
        },
    )


def dynotears_vanilla_scores(
    X: FloatArray,
    variable_names: list[str] | None = None,
    max_lag: int = 1,
    lambda_l1: float = 0.01,
    threshold: float = 0.05,
    include_contemporaneous: bool = False,
    missing_policy: str = "ffill",
    max_iter: int = 100,
    max_outer_iter: int = 8,
    standardize: bool = True,
) -> BaselineResult:
    """DYNOTEARS-like baseline without Fisher weighting/scoring."""
    start = time.perf_counter()
    X_clean = _clean(X, missing_policy)
    model = IGDynoTears(
        max_lag=max_lag,
        include_contemporaneous=include_contemporaneous,
        lambda_l1=lambda_l1,
        fisher_weighted=False,
        two_stage_fisher=False,
        standardize=standardize,
        threshold=threshold,
        max_iter=max_iter,
        max_outer_iter=max_outer_iter,
    ).fit(X_clean, variable_names=variable_names)
    result = model.to_result()
    runtime = time.perf_counter() - start
    return BaselineResult(
        method="dynotears_vanilla",
        scores=_zero_diagonal(result.summary_score),
        runtime_sec=runtime,
        variable_names=_names(result.summary_score.shape[0], variable_names),
        metadata={
            "lambda_l1": float(lambda_l1),
            "max_lag": int(max_lag),
            "standardize": bool(standardize),
        },
    )


def dynotears_raw_score(
    X: FloatArray,
    variable_names: list[str] | None = None,
    max_lag: int = 1,
    lambda_l1: float = 0.01,
    threshold: float = 0.05,
    include_contemporaneous: bool = False,
    missing_policy: str = "ffill",
    max_iter: int = 100,
    max_outer_iter: int = 8,
    standardize: bool = True,
) -> BaselineResult:
    result = dynotears_vanilla_scores(
        X,
        variable_names=variable_names,
        max_lag=max_lag,
        lambda_l1=lambda_l1,
        threshold=threshold,
        include_contemporaneous=include_contemporaneous,
        missing_policy=missing_policy,
        max_iter=max_iter,
        max_outer_iter=max_outer_iter,
        standardize=standardize,
    )
    return BaselineResult(
        method="dynotears_raw_score",
        scores=result.scores,
        runtime_sec=result.runtime_sec,
        variable_names=result.variable_names,
        metadata=result.metadata,
    )


def ig_dynotears_fisher_penalty_off(
    X: FloatArray,
    variable_names: list[str] | None = None,
    max_lag: int = 1,
    lambda_l1: float = 0.01,
    threshold: float = 0.05,
    include_contemporaneous: bool = False,
    missing_policy: str = "ffill",
    max_iter: int = 100,
    max_outer_iter: int = 8,
    standardize: bool = True,
) -> BaselineResult:
    """Use Fisher edge scoring after fitting with raw L1 instead of Fisher-weighted L1."""
    start = time.perf_counter()
    X_clean = _clean(X, missing_policy)
    model = IGDynoTears(
        max_lag=max_lag,
        include_contemporaneous=include_contemporaneous,
        lambda_l1=lambda_l1,
        fisher_weighted=False,
        two_stage_fisher=False,
        standardize=standardize,
        threshold=threshold,
        max_iter=max_iter,
        max_outer_iter=max_outer_iter,
    ).fit(X_clean, variable_names=variable_names)
    result = model.to_result()
    runtime = time.perf_counter() - start
    return BaselineResult(
        method="ig_dynotears_fisher_penalty_off",
        scores=_zero_diagonal(result.summary_fisher_score),
        runtime_sec=runtime,
        variable_names=_names(result.summary_fisher_score.shape[0], variable_names),
        metadata={
            "lambda_l1": float(lambda_l1),
            "max_lag": int(max_lag),
            "standardize": bool(standardize),
        },
    )


def ig_dynotears_fisher_score_no_standardize(
    *args: Any,
    **kwargs: Any,
) -> BaselineResult:
    kwargs["standardize"] = False
    result = ig_dynotears_fisher_score(*args, **kwargs)
    return BaselineResult(
        method="ig_dynotears_fisher_score_no_standardize",
        scores=result.scores,
        runtime_sec=result.runtime_sec,
        variable_names=result.variable_names,
        metadata=result.metadata,
    )


def dynotears_vanilla_no_standardize(
    *args: Any,
    **kwargs: Any,
) -> BaselineResult:
    kwargs["standardize"] = False
    result = dynotears_vanilla_scores(*args, **kwargs)
    return BaselineResult(
        method="dynotears_vanilla_no_standardize",
        scores=result.scores,
        runtime_sec=result.runtime_sec,
        variable_names=result.variable_names,
        metadata=result.metadata,
    )


def dynotears_raw_score_no_standardize(
    *args: Any,
    **kwargs: Any,
) -> BaselineResult:
    kwargs["standardize"] = False
    result = dynotears_raw_score(*args, **kwargs)
    return BaselineResult(
        method="dynotears_raw_score_no_standardize",
        scores=result.scores,
        runtime_sec=result.runtime_sec,
        variable_names=result.variable_names,
        metadata=result.metadata,
    )


def ig_dynotears_fisher_penalty_off_no_standardize(
    *args: Any,
    **kwargs: Any,
) -> BaselineResult:
    kwargs["standardize"] = False
    result = ig_dynotears_fisher_penalty_off(*args, **kwargs)
    return BaselineResult(
        method="ig_dynotears_fisher_penalty_off_no_standardize",
        scores=result.scores,
        runtime_sec=result.runtime_sec,
        variable_names=result.variable_names,
        metadata=result.metadata,
    )


def ig_dynotears_two_stage_fisher(
    *args: Any,
    **kwargs: Any,
) -> BaselineResult:
    kwargs["standardize"] = True
    kwargs["two_stage_fisher"] = True
    result = ig_dynotears_fisher_score(*args, **kwargs)
    return BaselineResult(
        method="ig_dynotears_two_stage_fisher",
        scores=result.scores,
        runtime_sec=result.runtime_sec,
        variable_names=result.variable_names,
        metadata=result.metadata,
    )


def conditional_var_granger_scores(
    X: FloatArray,
    variable_names: list[str] | None = None,
    max_lag: int = 1,
    ridge_alpha: float = 1e-3,
    missing_policy: str = "ffill",
) -> BaselineResult:
    """Conditional global VAR-Granger baseline using self-vs-full predictive loss."""
    start = time.perf_counter()
    X_clean = _clean(X, missing_policy)
    X_cur, Y_lag, _, _ = build_lagged_matrices(X_clean, max_lag=max_lag)
    d = X_cur.shape[1]
    scores = np.zeros((d, d), dtype=float)
    full_model = Ridge(alpha=ridge_alpha, fit_intercept=True)

    for target in range(d):
        y = X_cur[:, target]
        full_model.fit(Y_lag, y)
        y_full = full_model.predict(Y_lag)
        mse_full = float(np.mean((y - y_full) ** 2))
        for source in range(d):
            if source == target:
                continue
            keep_cols = [idx for idx in range(Y_lag.shape[1]) if idx % d != source]
            if not keep_cols:
                continue
            restricted = Ridge(alpha=ridge_alpha, fit_intercept=True)
            restricted.fit(Y_lag[:, keep_cols], y)
            y_restricted = restricted.predict(Y_lag[:, keep_cols])
            mse_restricted = float(np.mean((y - y_restricted) ** 2))
            if mse_restricted > 0:
                scores[source, target] = max(0.0, 1.0 - mse_full / mse_restricted)

    runtime = time.perf_counter() - start
    return BaselineResult(
        method="conditional_var_granger",
        scores=_zero_diagonal(scores),
        runtime_sec=runtime,
        variable_names=_names(d, variable_names),
        metadata={"ridge_alpha": float(ridge_alpha), "max_lag": int(max_lag)},
    )


def kl_gain_post_selection_scores(
    X: FloatArray,
    variable_names: list[str] | None = None,
    max_lag: int = 1,
    ridge_alpha: float = 1e-3,
    missing_policy: str = "ffill",
) -> BaselineResult:
    """Gaussian NLL/KL-gain post-selection score for each candidate source."""
    start = time.perf_counter()
    X_clean = _clean(X, missing_policy)
    X_cur, Y_lag, _, _ = build_lagged_matrices(X_clean, max_lag=max_lag)
    d = X_cur.shape[1]
    scores = np.zeros((d, d), dtype=float)

    for target in range(d):
        y = X_cur[:, target]
        full = Ridge(alpha=ridge_alpha, fit_intercept=True).fit(Y_lag, y)
        mse_full = float(np.mean((y - full.predict(Y_lag)) ** 2))
        mse_full = max(mse_full, 1e-12)
        for source in range(d):
            if source == target:
                continue
            keep_cols = [idx for idx in range(Y_lag.shape[1]) if idx % d != source]
            restricted = Ridge(alpha=ridge_alpha, fit_intercept=True).fit(Y_lag[:, keep_cols], y)
            mse_restricted = float(
                np.mean((y - restricted.predict(Y_lag[:, keep_cols])) ** 2)
            )
            mse_restricted = max(mse_restricted, 1e-12)
            scores[source, target] = max(0.0, 0.5 * np.log(mse_restricted / mse_full))

    runtime = time.perf_counter() - start
    return BaselineResult(
        method="kl_gain_post_selection",
        scores=_zero_diagonal(scores),
        runtime_sec=runtime,
        variable_names=_names(d, variable_names),
        metadata={"ridge_alpha": float(ridge_alpha), "max_lag": int(max_lag)},
    )


def _sigmoid(eta: FloatArray) -> FloatArray:
    eta_arr = np.asarray(eta, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(eta_arr, -30.0, 30.0)))


def _fit_family_eta(
    design: FloatArray,
    y: FloatArray,
    family: str,
    alpha: float,
    max_iter: int,
) -> tuple[FloatArray, FloatArray, float]:
    family_norm = family.lower()
    if family_norm == "gaussian":
        model = Ridge(alpha=alpha, fit_intercept=True).fit(design, y)
        coef = np.asarray(model.coef_, dtype=float)
        intercept = float(model.intercept_)
    elif family_norm == "bernoulli":
        y_bin = (np.asarray(y, dtype=float) > 0.5).astype(int)
        if np.unique(y_bin).size < 2:
            p = float(np.clip(np.mean(y_bin), 1e-6, 1.0 - 1e-6))
            coef = np.zeros(design.shape[1], dtype=float)
            intercept = float(np.log(p / (1.0 - p)))
        else:
            C = 1.0 / max(float(alpha), 1e-6)
            model = LogisticRegression(
                C=C,
                penalty="l2",
                solver="lbfgs",
                fit_intercept=True,
                max_iter=max(200, int(max_iter)),
            ).fit(design, y_bin)
            coef = np.asarray(model.coef_[0], dtype=float)
            intercept = float(model.intercept_[0])
    elif family_norm == "poisson":
        y_pos = np.maximum(np.asarray(y, dtype=float), 0.0)
        if float(np.max(y_pos)) <= 1e-12:
            coef = np.zeros(design.shape[1], dtype=float)
            intercept = float(np.log(1e-6))
        else:
            model = PoissonRegressor(
                alpha=float(alpha),
                fit_intercept=True,
                max_iter=max(200, int(max_iter)),
            ).fit(design, y_pos)
            coef = np.asarray(model.coef_, dtype=float)
            intercept = float(model.intercept_)
    else:
        raise ValueError(f"Unsupported family: {family}")
    eta = np.asarray(design @ coef + intercept, dtype=float)
    return coef, eta, intercept


def _family_nll(y: FloatArray, eta: FloatArray, family: str) -> float:
    y_arr = np.asarray(y, dtype=float)
    eta_arr = np.asarray(eta, dtype=float)
    family_norm = family.lower()
    if family_norm == "gaussian":
        resid = y_arr - eta_arr
        sigma2 = max(float(np.mean(resid * resid)), 1e-12)
        return float(0.5 * np.mean(resid * resid / sigma2 + np.log(sigma2)))
    if family_norm == "bernoulli":
        y_bin = (y_arr > 0.5).astype(float)
        eta_clip = np.clip(eta_arr, -30.0, 30.0)
        return float(np.mean(np.logaddexp(0.0, eta_clip) - y_bin * eta_clip))
    if family_norm == "poisson":
        y_pos = np.maximum(y_arr, 0.0)
        eta_clip = np.clip(eta_arr, -8.0, 6.0)
        return float(np.mean(np.exp(eta_clip) - y_pos * eta_clip))
    raise ValueError(f"Unsupported family: {family}")


def _initial_intercept(y: FloatArray, family: str) -> float:
    y_arr = np.asarray(y, dtype=float)
    family_norm = family.lower()
    if family_norm == "gaussian":
        return float(np.mean(y_arr))
    if family_norm == "bernoulli":
        p = float(np.clip(np.mean(y_arr > 0.5), 1e-6, 1.0 - 1e-6))
        return float(np.log(p / (1.0 - p)))
    if family_norm == "poisson":
        rate = float(np.clip(np.mean(np.maximum(y_arr, 0.0)), 1e-6, 1e6))
        return float(np.log(rate))
    raise ValueError(f"Unsupported family: {family}")


def _family_loss_grad(
    y: FloatArray,
    eta: FloatArray,
    family: str,
    gaussian_sigma2: float,
) -> tuple[float, FloatArray]:
    y_arr = np.asarray(y, dtype=float)
    eta_arr = np.asarray(eta, dtype=float)
    family_norm = family.lower()
    if family_norm == "gaussian":
        sigma2 = max(float(gaussian_sigma2), 1e-12)
        resid = eta_arr - y_arr
        loss = 0.5 * float(np.mean(resid * resid / sigma2 + np.log(sigma2)))
        grad_eta = resid / sigma2 / max(y_arr.shape[0], 1)
        return loss, grad_eta
    if family_norm == "bernoulli":
        y_bin = (y_arr > 0.5).astype(float)
        eta_clip = np.clip(eta_arr, -30.0, 30.0)
        prob = _sigmoid(eta_clip)
        loss = float(np.mean(np.logaddexp(0.0, eta_clip) - y_bin * eta_clip))
        grad_eta = (prob - y_bin) / max(y_arr.shape[0], 1)
        return loss, grad_eta
    if family_norm == "poisson":
        y_pos = np.maximum(y_arr, 0.0)
        eta_clip = np.clip(eta_arr, -8.0, 6.0)
        rate = np.exp(eta_clip)
        loss = float(np.mean(rate - y_pos * eta_clip))
        grad_eta = (rate - y_pos) / max(y_arr.shape[0], 1)
        grad_eta = np.where((eta_arr < -8.0) | (eta_arr > 6.0), 0.0, grad_eta)
        return loss, grad_eta
    raise ValueError(f"Unsupported family: {family}")


def _baseline_fisher_weights(
    design: FloatArray,
    y: FloatArray,
    family: str,
    intercept: float,
) -> FloatArray:
    family_norm = family.lower()
    if family_norm == "gaussian":
        curvature = np.full(design.shape[0], 1.0 / max(float(np.var(y)), 1e-12))
    elif family_norm == "bernoulli":
        p = _sigmoid(np.full(design.shape[0], intercept, dtype=float))
        curvature = p * (1.0 - p)
    elif family_norm == "poisson":
        curvature = np.exp(np.clip(np.full(design.shape[0], intercept, dtype=float), -8.0, 6.0))
    else:
        raise ValueError(f"Unsupported family: {family}")
    weights = np.sqrt(np.mean(curvature[:, None] * design * design, axis=0) + 1e-12)
    return np.asarray(np.where(weights < 1e-8, 1.0, weights), dtype=float)


def _fit_family_l1_eta(
    design: FloatArray,
    y: FloatArray,
    family: str,
    lambda_l1: float,
    max_iter: int,
) -> tuple[FloatArray, FloatArray, float, dict[str, Any]]:
    n_features = design.shape[1]
    intercept0 = _initial_intercept(y, family)
    weights = _baseline_fisher_weights(design, y, family, intercept0)
    gaussian_sigma2 = max(float(np.var(y)), 1e-12)
    z0 = np.zeros(2 * n_features + 1, dtype=float)
    z0[-1] = intercept0
    bounds = [(0.0, None)] * (2 * n_features) + [(None, None)]

    def unpack(z: FloatArray) -> tuple[FloatArray, float]:
        coef = z[:n_features] - z[n_features : 2 * n_features]
        return coef, float(z[-1])

    def objective(z: FloatArray) -> tuple[float, FloatArray]:
        coef, intercept = unpack(z)
        eta = design @ coef + intercept
        loss, grad_eta = _family_loss_grad(y, eta, family, gaussian_sigma2=gaussian_sigma2)
        grad_coef = design.T @ grad_eta
        grad_intercept = float(np.sum(grad_eta))
        penalty = float(lambda_l1) * float(np.sum(weights * (z[:n_features] + z[n_features : 2 * n_features])))
        grad = np.zeros_like(z)
        grad[:n_features] = grad_coef + float(lambda_l1) * weights
        grad[n_features : 2 * n_features] = -grad_coef + float(lambda_l1) * weights
        grad[-1] = grad_intercept
        obj = loss + penalty
        if not np.isfinite(obj) or not np.all(np.isfinite(grad)):
            raise FloatingPointError("Family-aware optimizer produced NaN/Inf.")
        return obj, grad

    opt = minimize(
        objective,
        z0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": max(50, int(max_iter)), "ftol": 1e-9, "gtol": 1e-6, "maxls": 50},
    )
    coef, intercept = unpack(np.asarray(opt.x, dtype=float))
    eta = np.asarray(design @ coef + intercept, dtype=float)
    diagnostics = {
        "optimizer_success": bool(opt.success),
        "optimizer_message": str(opt.message),
        "objective": float(opt.fun),
        "nit": int(getattr(opt, "nit", 0)),
    }
    return coef, eta, intercept, diagnostics


def family_aware_nll_gain_scores(
    X: FloatArray,
    variable_names: list[str] | None = None,
    max_lag: int = 1,
    families: list[str] | None = None,
    ridge_alpha: float = 1e-3,
    missing_policy: str = "ffill",
    max_iter: int = 100,
) -> BaselineResult:
    """Family-aware lag ablation score using Gaussian/Bernoulli/Poisson NLL gains.

    This v0 is intentionally a fast post-selection scorer: it fits one full conditional model per
    target and measures the NLL increase after removing each source-lag block from that fitted model.
    """
    start = time.perf_counter()
    X_clean = _clean(X, missing_policy)
    X_cur, Y_lag, _, _ = build_lagged_matrices(X_clean, max_lag=max_lag)
    d = X_cur.shape[1]
    design_mean = np.mean(Y_lag, axis=0)
    design_scale = np.std(Y_lag, axis=0)
    design_scale = np.where(design_scale < 1e-12, 1.0, design_scale)
    Y_design = (Y_lag - design_mean) / design_scale
    if families is None:
        family_list = ["gaussian"] * d
    else:
        if len(families) != d:
            raise ValueError("families length must equal the number of variables.")
        family_list = [str(f).lower() for f in families]
    scores = np.zeros((d, d), dtype=float)

    for target in range(d):
        family = family_list[target]
        y = X_cur[:, target]
        coef, eta_full, _ = _fit_family_eta(
            Y_design,
            y,
            family=family,
            alpha=ridge_alpha,
            max_iter=max_iter,
        )
        full_nll = _family_nll(y, eta_full, family)
        for source in range(d):
            if source == target:
                continue
            best_gain = 0.0
            for lag in range(max_lag):
                col = lag * d + source
                eta_restricted = eta_full - Y_design[:, col] * coef[col]
                restricted_nll = _family_nll(y, eta_restricted, family)
                best_gain = max(best_gain, restricted_nll - full_nll)
            scores[source, target] = max(0.0, best_gain)

    runtime = time.perf_counter() - start
    return BaselineResult(
        method="ig_dynotears_family_aware_v0",
        scores=_zero_diagonal(scores),
        runtime_sec=runtime,
        variable_names=_names(d, variable_names),
        metadata={
            "max_lag": int(max_lag),
            "ridge_alpha": float(ridge_alpha),
            "families": ",".join(family_list),
            "score_type": "family_nll_gain",
        },
    )


def family_aware_l1_optimizer_scores(
    X: FloatArray,
    variable_names: list[str] | None = None,
    max_lag: int = 1,
    families: list[str] | None = None,
    lambda_l1: float = 0.01,
    missing_policy: str = "ffill",
    max_iter: int = 100,
) -> BaselineResult:
    """Lagged-only family-aware optimizer with Gaussian/Bernoulli/Poisson NLL.

    Unlike ``ig_dynotears_family_aware_v0``, this method optimizes the family-specific NLL
    with an L1 penalty before computing source-lag NLL gains. It is intentionally lagged-only:
    contemporaneous acyclicity and hidden-confounder correction are left for later stages.
    """
    start = time.perf_counter()
    X_clean = _clean(X, missing_policy)
    X_cur, Y_lag, _, _ = build_lagged_matrices(X_clean, max_lag=max_lag)
    d = X_cur.shape[1]
    design_mean = np.mean(Y_lag, axis=0)
    design_scale = np.std(Y_lag, axis=0)
    design_scale = np.where(design_scale < 1e-12, 1.0, design_scale)
    Y_design = (Y_lag - design_mean) / design_scale
    if families is None:
        family_list = ["gaussian"] * d
    else:
        if len(families) != d:
            raise ValueError("families length must equal the number of variables.")
        family_list = [str(f).lower() for f in families]

    scores = np.zeros((d, d), dtype=float)
    optimizer_success: list[bool] = []
    optimizer_messages: list[str] = []
    for target in range(d):
        family = family_list[target]
        y = X_cur[:, target]
        coef, eta_full, _, diag = _fit_family_l1_eta(
            Y_design,
            y,
            family=family,
            lambda_l1=lambda_l1,
            max_iter=max_iter,
        )
        optimizer_success.append(bool(diag["optimizer_success"]))
        optimizer_messages.append(str(diag["optimizer_message"]))
        full_nll = _family_nll(y, eta_full, family)
        for source in range(d):
            if source == target:
                continue
            best_gain = 0.0
            for lag in range(max_lag):
                col = lag * d + source
                eta_restricted = eta_full - Y_design[:, col] * coef[col]
                restricted_nll = _family_nll(y, eta_restricted, family)
                best_gain = max(best_gain, restricted_nll - full_nll)
            scores[source, target] = max(0.0, best_gain)

    runtime = time.perf_counter() - start
    return BaselineResult(
        method="ig_dynotears_family_aware_optimizer_v0",
        scores=_zero_diagonal(scores),
        runtime_sec=runtime,
        variable_names=_names(d, variable_names),
        metadata={
            "max_lag": int(max_lag),
            "lambda_l1": float(lambda_l1),
            "families": ",".join(family_list),
            "score_type": "family_nll_gain_after_l1_optimization",
            "include_contemporaneous": False,
            "optimizer_success_all": bool(all(optimizer_success)),
            "optimizer_messages": optimizer_messages,
        },
    )


def lagged_correlation_scores(
    X: FloatArray,
    variable_names: list[str] | None = None,
    max_lag: int = 1,
    missing_policy: str = "ffill",
) -> BaselineResult:
    """Pairwise max absolute lag-correlation sanity baseline."""
    start = time.perf_counter()
    X_clean = _clean(X, missing_policy)
    X_cur, Y_lag, _, _ = build_lagged_matrices(X_clean, max_lag=max_lag)
    d = X_cur.shape[1]
    scores = np.zeros((d, d), dtype=float)
    for source in range(d):
        for target in range(d):
            if source == target:
                continue
            best = 0.0
            y = X_cur[:, target]
            y_std = float(np.std(y))
            if y_std <= 1e-12:
                continue
            for lag in range(max_lag):
                x = Y_lag[:, lag * d + source]
                x_std = float(np.std(x))
                if x_std <= 1e-12:
                    continue
                corr = float(np.corrcoef(x, y)[0, 1])
                if np.isfinite(corr):
                    best = max(best, abs(corr))
            scores[source, target] = best
    runtime = time.perf_counter() - start
    return BaselineResult(
        method="lagged_correlation",
        scores=_zero_diagonal(scores),
        runtime_sec=runtime,
        variable_names=_names(d, variable_names),
        metadata={"max_lag": int(max_lag)},
    )


def pcmci_scores(
    X: FloatArray,
    variable_names: list[str] | None = None,
    max_lag: int = 1,
    pc_alpha: float = 0.2,
    method: str = "pcmci",
    missing_policy: str = "ffill",
) -> BaselineResult:
    """PCMCI/PCMCI+ baseline using Tigramite ParCorr."""
    start = time.perf_counter()
    from tigramite.data_processing import DataFrame
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    X_clean = _clean(X, missing_policy)
    X3 = X_clean[None, :, :] if X_clean.ndim == 2 else X_clean
    d = X3.shape[-1]
    scores_accum = np.zeros((d, d), dtype=float)
    count = 0
    names = _names(d, variable_names)
    for traj in X3:
        if traj.shape[0] <= max_lag + 3:
            continue
        dataframe = DataFrame(traj, var_names=names)
        pcmci = PCMCI(
            dataframe=dataframe,
            cond_ind_test=ParCorr(significance="analytic"),
            verbosity=0,
        )
        if method == "pcmci_plus":
            result = pcmci.run_pcmciplus(tau_min=1, tau_max=max_lag, pc_alpha=pc_alpha)
        else:
            result = pcmci.run_pcmci(tau_min=1, tau_max=max_lag, pc_alpha=pc_alpha)
        p_matrix = np.asarray(result["p_matrix"], dtype=float)
        val_matrix = np.abs(np.asarray(result["val_matrix"], dtype=float))
        lag_scores = -np.log10(np.clip(p_matrix[:, :, 1 : max_lag + 1], 1e-300, 1.0))
        lag_scores *= np.nan_to_num(val_matrix[:, :, 1 : max_lag + 1], nan=0.0)
        scores_accum += np.max(lag_scores, axis=2)
        count += 1
    if count:
        scores = scores_accum / count
    else:
        scores = scores_accum
    runtime = time.perf_counter() - start
    return BaselineResult(
        method=method,
        scores=_zero_diagonal(scores),
        runtime_sec=runtime,
        variable_names=names,
        metadata={"pc_alpha": float(pc_alpha), "max_lag": int(max_lag)},
    )


def _discretize_quantile(X: FloatArray, n_bins: int) -> NDArray[np.int64]:
    arr = np.asarray(X, dtype=float)
    out = np.zeros(arr.shape, dtype=np.int64)
    flat = arr.reshape(-1, arr.shape[-1])
    for j in range(arr.shape[-1]):
        col = flat[:, j]
        qs = np.nanquantile(col, np.linspace(0, 1, n_bins + 1)[1:-1])
        bins = np.unique(qs)
        out[..., j] = np.digitize(arr[..., j], bins, right=False).astype(np.int64)
    return out


def transfer_entropy_scores(
    X: FloatArray,
    variable_names: list[str] | None = None,
    max_lag: int = 1,
    history: int = 1,
    n_bins: int = 6,
    missing_policy: str = "ffill",
) -> BaselineResult:
    """Pairwise transfer entropy baseline using pyinform on discretized variables."""
    start = time.perf_counter()
    import pyinform

    X_clean = _clean(X, missing_policy)
    X3 = X_clean[None, :, :] if X_clean.ndim == 2 else X_clean
    X_disc = _discretize_quantile(X3, n_bins=n_bins)
    d = X_disc.shape[-1]
    scores = np.zeros((d, d), dtype=float)
    counts = np.zeros((d, d), dtype=float)
    for source in range(d):
        for target in range(d):
            if source == target:
                continue
            best = 0.0
            for lag in range(1, max_lag + 1):
                vals = []
                for traj in X_disc:
                    if traj.shape[0] <= lag + history + 1:
                        continue
                    src = traj[:-lag, source]
                    dst = traj[lag:, target]
                    try:
                        vals.append(float(pyinform.transfer_entropy(src, dst, k=history)))
                    except Exception:
                        continue
                if vals:
                    best = max(best, float(np.nanmean(vals)))
            scores[source, target] = best
            counts[source, target] = 1.0
    runtime = time.perf_counter() - start
    return BaselineResult(
        method="transfer_entropy",
        scores=_zero_diagonal(scores),
        runtime_sec=runtime,
        variable_names=_names(d, variable_names),
        metadata={"history": int(history), "n_bins": int(n_bins), "max_lag": int(max_lag)},
    )


BASELINE_REGISTRY = {
    "ig_dynotears": ig_dynotears_scores,
    "ig_dynotears_fisher_score": ig_dynotears_fisher_score,
    "ig_dynotears_raw_score": ig_dynotears_raw_score,
    "ig_dynotears_fisher_score_original_scale": ig_dynotears_fisher_score_original_scale,
    "ig_dynotears_fisher_score_no_standardize": ig_dynotears_fisher_score_no_standardize,
    "ig_dynotears_fisher_penalty_off": ig_dynotears_fisher_penalty_off,
    "ig_dynotears_fisher_penalty_off_no_standardize": ig_dynotears_fisher_penalty_off_no_standardize,
    "ig_dynotears_two_stage_fisher": ig_dynotears_two_stage_fisher,
    "dynotears_vanilla": dynotears_vanilla_scores,
    "dynotears_vanilla_no_standardize": dynotears_vanilla_no_standardize,
    "dynotears_raw_score": dynotears_raw_score,
    "dynotears_raw_score_no_standardize": dynotears_raw_score_no_standardize,
    "conditional_var_granger": conditional_var_granger_scores,
    "kl_gain_post_selection": kl_gain_post_selection_scores,
    "ig_dynotears_family_aware_v0": family_aware_nll_gain_scores,
    "ig_dynotears_family_aware_optimizer_v0": family_aware_l1_optimizer_scores,
    "lagged_correlation": lagged_correlation_scores,
    "pcmci": lambda *args, **kwargs: pcmci_scores(*args, method="pcmci", **kwargs),
    "pcmci_plus": lambda *args, **kwargs: pcmci_scores(*args, method="pcmci_plus", **kwargs),
    "transfer_entropy": transfer_entropy_scores,
}
