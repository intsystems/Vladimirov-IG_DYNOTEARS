from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
Family = Literal["gaussian", "bernoulli", "poisson"]


@dataclass(frozen=True)
class SyntheticVAR:
    X: FloatArray
    true_summary_adj: FloatArray
    true_lagged_adj: FloatArray
    coefficients: FloatArray
    variable_names: list[str]


@dataclass(frozen=True)
class MixedFamilyDBN:
    X: FloatArray
    true_summary_adj: FloatArray
    true_lagged_adj: FloatArray
    coefficients: FloatArray
    intercept: FloatArray
    families: list[Family]
    gaussian_sigma: FloatArray
    oracle_effect: FloatArray
    variable_names: list[str]
    source_scale: FloatArray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def oracle_edge_effects_frame(self) -> pd.DataFrame:
        rows = []
        for lag_idx in range(self.oracle_effect.shape[0]):
            for i, source in enumerate(self.variable_names):
                for j, target in enumerate(self.variable_names):
                    if i == j:
                        continue
                    rows.append(
                        {
                            "source": source,
                            "target": target,
                            "lag": lag_idx + 1,
                            "oracle_kl_effect": float(self.oracle_effect[lag_idx, i, j]),
                            "coefficient": float(self.coefficients[lag_idx, i, j]),
                            "is_edge": int(abs(self.coefficients[lag_idx, i, j]) > 1e-12),
                            "target_family": self.families[j],
                            "source_scale": float(self.source_scale[i])
                            if self.source_scale is not None
                            else 1.0,
                        }
                    )
        return pd.DataFrame(rows)


def generate_synthetic_var(
    n_points: int = 400,
    n_vars: int = 5,
    max_lag: int = 2,
    n_edges: int | None = None,
    noise_scale: float = 0.3,
    self_strength: float = 0.2,
    edge_strength: float = 0.7,
    seed: int | None = 0,
) -> SyntheticVAR:
    """Generate a stable linear/nonlinear VAR-style benchmark with known lagged graph."""
    rng = np.random.default_rng(seed)
    n_edges = max(1, n_vars - 1) if n_edges is None else int(n_edges)
    coeff = np.zeros((max_lag, n_vars, n_vars), dtype=float)
    candidates = [(i, j) for i in range(n_vars) for j in range(n_vars) if i != j]
    rng.shuffle(candidates)
    for i, j in candidates[:n_edges]:
        lag = int(rng.integers(1, max_lag + 1))
        sign = float(rng.choice([-1.0, 1.0]))
        coeff[lag - 1, i, j] = sign * edge_strength * rng.uniform(0.55, 1.0)
    for j in range(n_vars):
        coeff[0, j, j] = self_strength

    burn = 100 + 5 * max_lag
    total = n_points + burn + max_lag
    X = rng.normal(scale=noise_scale, size=(total, n_vars))
    for t in range(max_lag, total):
        value = np.zeros(n_vars, dtype=float)
        for lag in range(1, max_lag + 1):
            value += np.tanh(X[t - lag]) @ coeff[lag - 1]
        X[t] = value + rng.normal(scale=noise_scale, size=n_vars)

    out = X[burn : burn + n_points]
    true_lagged = (np.abs(coeff) > 1e-12).astype(int)
    # Summary graph excludes self-lag for graph-recovery metrics by default.
    true_summary = (np.max(true_lagged, axis=0) > 0).astype(int)
    np.fill_diagonal(true_summary, 0)
    names = [f"X{i}" for i in range(n_vars)]
    return SyntheticVAR(out, true_summary, true_lagged, coeff, names)


def _regime_families(regime: str, n_vars: int) -> list[Family]:
    if regime in {"S0_gaussian_sanity", "S1_unequal_scale_gaussian"}:
        return ["gaussian"] * n_vars
    cycle: list[Family] = ["gaussian", "bernoulli", "poisson"]
    return [cycle[i % len(cycle)] for i in range(n_vars)]


def _regime_sigma(regime: str, n_vars: int) -> FloatArray:
    if regime in {
        "S1_unequal_scale_gaussian",
        "S4_coefficient_equalized",
        "S6_anti_coefficient_effect",
    }:
        return np.geomspace(0.25, 2.5, n_vars)
    return np.ones(n_vars, dtype=float) * 0.7


def _regime_source_scale(
    regime: str,
    n_vars: int,
    rng: np.random.Generator,
) -> FloatArray:
    if regime in {
        "S3_distributional_effect_equalized",
        "S4_coefficient_equalized",
        "S6_anti_coefficient_effect",
    }:
        scale = np.geomspace(0.25, 3.0, n_vars)
        rng.shuffle(scale)
        return scale.astype(float)
    return np.ones(n_vars, dtype=float)


def _regime_intercept(regime: str, families: list[Family]) -> FloatArray:
    intercept = np.zeros(len(families), dtype=float)
    for j, family in enumerate(families):
        if family == "bernoulli":
            if regime == "S6_anti_coefficient_effect":
                # Alternate saturated and near-boundary Bernoulli targets to decouple
                # coefficient size from local Fisher curvature.
                intercept[j] = 2.8 if j % 2 else 0.0
            else:
                intercept[j] = -0.4 + 0.2 * ((j % 3) - 1)
        elif family == "poisson":
            if regime == "S6_anti_coefficient_effect":
                intercept[j] = -1.5 if j % 2 else 0.5
            else:
                intercept[j] = -0.2 + 0.15 * ((j % 3) - 1)
    return intercept


def _fisher_proxy(family: Family, sigma: float, intercept: float) -> float:
    if family == "gaussian":
        return 1.0 / max(float(sigma) ** 2, 1e-12)
    if family == "bernoulli":
        p = 1.0 / (1.0 + np.exp(-float(np.clip(intercept, -30.0, 30.0))))
        return max(float(p * (1.0 - p)), 1e-4)
    return max(float(np.exp(np.clip(intercept, -6.0, 4.0))), 1e-4)


def _sample_graph(
    rng: np.random.Generator,
    n_vars: int,
    max_lag: int,
    n_edges: int,
    regime: str,
    families: list[Family],
    gaussian_sigma: FloatArray,
    intercept: FloatArray,
    source_scale: FloatArray,
) -> FloatArray:
    coeff = np.zeros((max_lag, n_vars, n_vars), dtype=float)
    candidates = [(i, j) for i in range(n_vars) for j in range(n_vars) if i != j]
    rng.shuffle(candidates)
    base = 0.45
    for edge_idx, (i, j) in enumerate(candidates[:n_edges]):
        lag = int(rng.integers(1, max_lag + 1))
        sign = float(rng.choice([-1.0, 1.0]))
        target_fisher = _fisher_proxy(families[j], gaussian_sigma[j], intercept[j])
        effect_proxy = max(np.sqrt(target_fisher) * float(source_scale[i]), 1e-6)
        if regime == "S3_distributional_effect_equalized":
            # Coefficients vary inversely to Fisher/source scale so the induced
            # distributional effect is approximately equalized.
            desired_effect = base * rng.uniform(0.9, 1.1)
            magnitude = desired_effect / effect_proxy
        elif regime == "S4_coefficient_equalized":
            # Raw coefficients are nearly equal; Fisher/source scale creates
            # distributional-effect variation.
            magnitude = base
        elif regime == "S6_anti_coefficient_effect":
            # Deliberately anti-align coefficient ranking with distributional-effect scale.
            # High Fisher/source potential gets smaller coefficients, and low potential gets
            # larger coefficients.
            magnitude = base / (effect_proxy**1.6)
        elif regime == "S1_unequal_scale_gaussian":
            magnitude = base * rng.uniform(0.85, 1.15)
        else:
            magnitude = base * rng.uniform(0.65, 1.25)
        coeff[lag - 1, i, j] = sign * float(np.clip(magnitude, 0.04, 2.0))

    # Stable self-history is useful for all regimes but excluded from summary graph metrics.
    for j in range(n_vars):
        coeff[0, j, j] = 0.2 if families[j] == "gaussian" else 0.08
    return coeff


def _conditional_fisher(
    eta: FloatArray,
    family: Family,
    sigma: float,
) -> FloatArray:
    if family == "gaussian":
        return np.ones_like(eta, dtype=float) / max(float(sigma) ** 2, 1e-12)
    if family == "bernoulli":
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -30.0, 30.0)))
        return np.clip(p * (1.0 - p), 1e-8, None)
    rate = np.exp(np.clip(eta, -6.0, 4.0))
    return np.clip(rate, 1e-8, None)


def _sample_family(
    rng: np.random.Generator,
    eta: float,
    family: Family,
    sigma: float,
) -> float:
    if family == "gaussian":
        return float(eta + rng.normal(scale=sigma))
    if family == "bernoulli":
        p = 1.0 / (1.0 + np.exp(-float(np.clip(eta, -30.0, 30.0))))
        return float(rng.binomial(1, p))
    rate = float(np.exp(np.clip(eta, -6.0, 3.0)))
    return float(rng.poisson(rate))


def _natural_parameters(
    X: FloatArray,
    coeff: FloatArray,
    intercept: FloatArray,
    t: int,
    families: list[Family],
    gaussian_sigma: FloatArray,
    source_scale: FloatArray | None = None,
    shift: FloatArray | None = None,
) -> FloatArray:
    del families, gaussian_sigma
    max_lag, n_vars, _ = coeff.shape
    scale = np.ones(n_vars, dtype=float) if source_scale is None else np.asarray(source_scale, dtype=float)
    eta = intercept.copy()
    if shift is not None:
        eta = eta + shift
    for lag in range(1, max_lag + 1):
        eta += (np.tanh(X[t - lag]) * scale) @ coeff[lag - 1]
    return eta


def _oracle_effects(
    X: FloatArray,
    coeff: FloatArray,
    intercept: FloatArray,
    families: list[Family],
    gaussian_sigma: FloatArray,
    source_scale: FloatArray | None = None,
) -> FloatArray:
    max_lag, n_vars, _ = coeff.shape
    scale = np.ones(n_vars, dtype=float) if source_scale is None else np.asarray(source_scale, dtype=float)
    effects = np.zeros_like(coeff)
    for lag in range(1, max_lag + 1):
        rows = range(max_lag, X.shape[0])
        for j, family in enumerate(families):
            eta_j = np.asarray(
                [
                    _natural_parameters(
                        X, coeff, intercept, t, families, gaussian_sigma, source_scale=scale
                    )[j]
                    for t in rows
                ],
                dtype=float,
            )
            fisher = _conditional_fisher(eta_j, family, gaussian_sigma[j])
            x_lag = X[max_lag - lag : X.shape[0] - lag]
            for i in range(n_vars):
                if i == j:
                    continue
                delta = coeff[lag - 1, i, j] * scale[i] * np.tanh(x_lag[:, i])
                effects[lag - 1, i, j] = float(np.sqrt(np.mean(fisher * delta**2)))
    return effects


def _spearman_array(x: FloatArray, y: FloatArray) -> float:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    if int(mask.sum()) < 2:
        return float("nan")
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]
    if np.unique(x_arr).size < 2 or np.unique(y_arr).size < 2:
        return float("nan")
    return float(pd.Series(x_arr).corr(pd.Series(y_arr), method="spearman"))


def _cv(values: FloatArray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    mean = float(np.mean(np.abs(arr)))
    if mean <= 1e-12:
        return float("nan")
    return float(np.std(arr) / mean)


def _rank_inversion_rate(x: FloatArray, y: FloatArray) -> float:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]
    if x_arr.size < 2:
        return float("nan")
    inversions = 0
    compared = 0
    for a in range(x_arr.size):
        for b in range(a + 1, x_arr.size):
            dx = x_arr[a] - x_arr[b]
            dy = y_arr[a] - y_arr[b]
            if abs(dx) <= 1e-12 or abs(dy) <= 1e-12:
                continue
            compared += 1
            if dx * dy < 0:
                inversions += 1
    if compared == 0:
        return float("nan")
    return float(inversions / compared)


def mixed_family_oracle_diagnostics(
    coeff: FloatArray,
    oracle_effect: FloatArray,
) -> dict[str, float]:
    """Summarize whether raw coefficients are a useful proxy for oracle KL effects."""
    coeff_abs = np.abs(np.asarray(coeff, dtype=float))
    oracle = np.asarray(oracle_effect, dtype=float)
    _, n_vars, _ = coeff_abs.shape
    off_diag_lagged = np.broadcast_to(~np.eye(n_vars, dtype=bool), coeff_abs.shape)
    true_lagged = (coeff_abs > 1e-12) & off_diag_lagged

    lagged_coeff = coeff_abs[true_lagged]
    lagged_oracle = oracle[true_lagged]

    summary_coeff = np.max(coeff_abs, axis=0)
    summary_oracle = np.max(oracle, axis=0)
    off_diag = ~np.eye(n_vars, dtype=bool)
    true_summary = (summary_coeff > 1e-12) & off_diag
    summary_coeff_true = summary_coeff[true_summary]
    summary_oracle_true = summary_oracle[true_summary]

    return {
        "abscoef_oracle_spearman_summary": _spearman_array(
            summary_coeff_true, summary_oracle_true
        ),
        "abscoef_oracle_spearman_lagged": _spearman_array(lagged_coeff, lagged_oracle),
        "coefficient_cv_true_edges": _cv(lagged_coeff),
        "oracle_effect_cv_true_edges": _cv(lagged_oracle),
        "rank_inversion_rate": _rank_inversion_rate(summary_coeff_true, summary_oracle_true),
    }


def generate_mixed_family_dbn(
    regime: str = "S2_mixed_family",
    n_points: int = 1000,
    n_vars: int = 8,
    max_lag: int = 2,
    n_edges: int | None = None,
    seed: int | None = 0,
    burn_in: int = 200,
) -> MixedFamilyDBN:
    """Generate a controlled exponential-family DBN benchmark.

    The generator is intentionally truth-first: it provides observed trajectories for the current
    Gaussian IG-DYNOTEARS v0 and oracle Fisher/KL edge effects for novelty evaluation.
    """
    valid = {
        "S0_gaussian_sanity",
        "S1_unequal_scale_gaussian",
        "S2_mixed_family",
        "S3_distributional_effect_equalized",
        "S4_coefficient_equalized",
        "S5_context_shift",
        "S6_anti_coefficient_effect",
    }
    if regime not in valid:
        raise ValueError(f"Unknown mixed-family regime: {regime}")
    n_edges = max(1, n_vars) if n_edges is None else int(n_edges)
    max_attempts = 25 if regime == "S6_anti_coefficient_effect" else 1
    best: MixedFamilyDBN | None = None

    for attempt in range(max_attempts):
        attempt_seed = None if seed is None else int(seed) + 1009 * attempt
        rng = np.random.default_rng(attempt_seed)
        families = _regime_families(regime, n_vars)
        gaussian_sigma = _regime_sigma(regime, n_vars)
        source_scale = _regime_source_scale(regime, n_vars, rng)
        intercept = _regime_intercept(regime, families)
        coeff = _sample_graph(
            rng,
            n_vars,
            max_lag,
            n_edges,
            regime,
            families,
            gaussian_sigma,
            intercept,
            source_scale,
        )

        total = int(n_points) + int(burn_in) + int(max_lag)
        X = np.zeros((total, n_vars), dtype=float)
        for t in range(max_lag):
            for j, family in enumerate(families):
                X[t, j] = _sample_family(rng, intercept[j], family, gaussian_sigma[j])

        shift = np.zeros(n_vars, dtype=float)
        shift_start = total // 2 if regime == "S5_context_shift" else total + 1
        for t in range(max_lag, total):
            if t >= shift_start:
                for j, family in enumerate(families):
                    if family == "gaussian":
                        shift[j] = 0.8 * ((j % 2) * 2 - 1)
                    elif family == "bernoulli":
                        shift[j] = 0.9
                    else:
                        shift[j] = -0.5
            eta = _natural_parameters(
                X,
                coeff,
                intercept,
                t,
                families,
                gaussian_sigma,
                source_scale=source_scale,
                shift=shift,
            )
            for j, family in enumerate(families):
                X[t, j] = _sample_family(rng, eta[j], family, gaussian_sigma[j])

        out = X[burn_in : burn_in + n_points].copy()
        true_lagged = (np.abs(coeff) > 1e-12).astype(int)
        true_summary = (np.max(true_lagged, axis=0) > 0).astype(int)
        np.fill_diagonal(true_summary, 0)
        oracle = _oracle_effects(
            out, coeff, intercept, families, gaussian_sigma, source_scale=source_scale
        )
        diagnostics = mixed_family_oracle_diagnostics(coeff, oracle)
        names = [f"X{i}" for i in range(n_vars)]
        metadata = {
            "regime": regime,
            "seed": seed,
            "attempt": int(attempt),
            "n_points": int(n_points),
            "n_vars": int(n_vars),
            "max_lag": int(max_lag),
            "n_edges": int(np.sum(true_summary)),
            "context_shift": bool(regime == "S5_context_shift"),
            "source_scale": source_scale.tolist(),
            **diagnostics,
        }
        candidate = MixedFamilyDBN(
            X=out,
            true_summary_adj=true_summary,
            true_lagged_adj=true_lagged,
            coefficients=coeff,
            intercept=intercept,
            families=families,
            gaussian_sigma=gaussian_sigma,
            oracle_effect=oracle,
            variable_names=names,
            source_scale=source_scale,
            metadata=metadata,
        )
        best = candidate
        if regime != "S6_anti_coefficient_effect":
            break
        spearman = diagnostics["abscoef_oracle_spearman_summary"]
        inversion = diagnostics["rank_inversion_rate"]
        if (np.isfinite(spearman) and spearman <= 0.35) or (
            np.isfinite(inversion) and inversion >= 0.45
        ):
            break

    if best is None:  # pragma: no cover - defensive guard
        raise RuntimeError("Failed to generate mixed-family DBN.")
    return best
