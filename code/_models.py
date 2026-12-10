"""Small, reproducible estimators shared by the public analysis entry points.

The functions in this module deliberately keep the estimation arithmetic
explicit.  They implement the same score/Hessian PPML and clustered OLS
covariance used by the source analyses, while keeping fitted vectors out of
the public result bundle unless an entry point chooses to save a table.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
try:  # statsmodels is used when available, but the release is numpy/scipy runnable.
    import statsmodels.api as sm
except ImportError:  # pragma: no cover - exercised in minimal clean environments
    sm = None


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def read_csv(path):
    try:
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8", low_memory=False)


def finite(x) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def fe_design(
    frame: pd.DataFrame,
    regressors: Sequence[str],
    fixed_effects: Sequence[str],
    *,
    intercept: bool = True,
) -> tuple[np.ndarray, list[str], dict[str, str]]:
    """Treatment-coded design with deterministic level ordering.

    The order matches the original public estimators: intercept, displayed
    regressors, then fixed-effect dummies.  Each fixed-effect block drops the
    lexicographically first level.
    """

    blocks: list[pd.DataFrame] = []
    types: dict[str, str] = {}
    if intercept:
        blocks.append(pd.DataFrame({"const": np.ones(len(frame))}, index=frame.index))
        types["const"] = "intercept"
    for col in regressors:
        if col not in frame:
            raise KeyError(f"missing regressor {col}")
        blocks.append(pd.DataFrame({col: numeric(frame[col]).to_numpy(float)}, index=frame.index))
        types[col] = "regressor"
    for col in fixed_effects:
        if col not in frame:
            raise KeyError(f"missing fixed effect {col}")
        levels = sorted(frame[col].astype(str).dropna().unique().tolist())
        if len(levels) < 2:
            continue
        vals = frame[col].astype(str)
        dummies = pd.get_dummies(vals, prefix=f"{col}_FE", dtype=float)
        # The source implementations use drop_first after sorted categories.
        dummies = dummies.reindex(columns=[f"{col}_FE_{x}" for x in levels], fill_value=0.0)
        dummies = dummies.iloc[:, 1:]
        blocks.append(dummies.set_axis(frame.index, axis=0))
        for name in dummies.columns:
            types[name] = f"{col}_fixed_effect"
    design = pd.concat(blocks, axis=1)
    return design.to_numpy(float), design.columns.astype(str).tolist(), types


def _cluster_cr1(scores: np.ndarray, clusters: Iterable, bread: np.ndarray, rank: int) -> tuple[np.ndarray, dict]:
    labels = np.asarray(pd.Series(clusters).astype(str))
    unique = pd.unique(labels)
    n, _ = scores.shape
    g = int(len(unique))
    if g <= 1 or n <= rank:
        raise ValueError(f"invalid CR1 dimensions n={n}, rank={rank}, G={g}")
    meat = np.zeros((scores.shape[1], scores.shape[1]), dtype=float)
    for label in unique:
        summed = scores[labels == label].sum(axis=0)
        meat += np.outer(summed, summed)
    factor = (g / (g - 1.0)) * ((n - 1.0) / (n - rank))
    cov = factor * bread @ meat @ bread
    cov = (cov + cov.T) / 2.0
    return cov, {
        "clusters": g,
        "n": n,
        "rank": int(rank),
        "cr1_factor": float(factor),
        "cr1_formula": "(G/(G-1))*((n-1)/(n-rank))",
    }


def fit_ppml(
    y: Sequence[float],
    X: np.ndarray,
    names: Sequence[str],
    offset: Sequence[float],
    clusters: Iterable,
    *,
    model_id: str = "PPML",
) -> dict:
    """Poisson QMLE with an explicit score/Hessian city-cluster sandwich."""

    y_arr = np.asarray(y, dtype=float)
    X_arr = np.asarray(X, dtype=float)
    off = np.asarray(offset, dtype=float)
    n, p = X_arr.shape
    rank = int(np.linalg.matrix_rank(X_arr))
    if rank != p:
        raise np.linalg.LinAlgError(f"design rank deficient: {rank}/{p}")
    if sm is not None:
        fit = sm.GLM(y_arr, X_arr, family=sm.families.Poisson(), offset=off).fit(
            disp=0, maxiter=500, tol=1e-10, method="IRLS"
        )
        beta = np.asarray(fit.params, dtype=float)
        converged = bool(getattr(fit, "converged", False))
        iterations = int(getattr(fit, "fit_history", {}).get("iteration", 0))
        deviance = float(getattr(fit, "deviance", np.nan))
        pearson = float(getattr(fit, "pearson_chi2", np.nan))
        loglik = float(getattr(fit, "llf", np.nan))
    else:
        beta, converged, iterations = _irls_ppml(y_arr, X_arr, off)
        mu0 = np.exp(np.clip(off + X_arr @ beta, -745.0, 709.0))
        deviance = float(2.0 * np.sum(np.where(y_arr > 0, y_arr * np.log(np.maximum(y_arr, 1e-300) / np.maximum(mu0, 1e-300)) - (y_arr - mu0), -(y_arr - mu0))))
        pearson = float(np.sum((y_arr - mu0) ** 2 / np.maximum(mu0, 1e-300)))
        loglik = float(np.sum(y_arr * np.log(np.maximum(mu0, 1e-300)) - mu0))
    mu = np.exp(np.clip(off + X_arr @ beta, -745.0, 709.0))
    hessian = X_arr.T @ (mu[:, None] * X_arr)
    bread = np.linalg.inv(hessian)
    scores = X_arr * (y_arr - mu)[:, None]
    cov, cmeta = _cluster_cr1(scores, clusters, bread, rank)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    labels = np.asarray(pd.Series(clusters).astype(str))
    G = int(pd.unique(labels).size)
    df = G - 1
    critical = float(stats.t.ppf(0.975, df))
    tval = np.divide(beta, se, out=np.full(p, np.nan), where=se > 0)
    pval = 2 * stats.t.sf(np.abs(tval), df)
    return {
        "model_id": model_id,
        "beta": beta,
        "covariance": cov,
        "se": se,
        "ci_low": beta - critical * se,
        "ci_high": beta + critical * se,
        "p_value": pval,
        "names": list(names),
        "n": n,
        "clusters": G,
        "df": df,
        "rank": rank,
        "dimension": p,
        "critical_t": critical,
        "iterations": iterations,
        "converged": converged,
        "status": "estimated" if converged else "not_converged",
        "offset": "lnW",
        "covariance_method": "Poisson score/Hessian cluster CR1 sandwich; t(G-1)",
        "covariance_meta": cmeta,
        "mu": mu,
        "deviance": deviance,
        "pearson_chi2": pearson,
        "loglik": loglik,
        "score_max_abs": float(np.max(np.abs(scores.sum(axis=0)))),
        "score_l2": float(np.linalg.norm(scores.sum(axis=0))),
        "fitted_min": float(np.min(mu)),
        "fitted_max": float(np.max(mu)),
        "names_types": {},
    }


def _irls_ppml(y: np.ndarray, X: np.ndarray, offset: np.ndarray, maxiter: int = 500, tol: float = 1e-10) -> tuple[np.ndarray, bool, int]:
    """Scaled Poisson solve used when statsmodels is unavailable.

    A quasi-Newton solve of the concave Poisson log likelihood is used rather
    than an unscaled IRLS normal-equation solve.  The latter can take a nearly
    singular weather/fixed-effect step in a minimal environment.  Parameters
    are transformed back after optimization, so fitted means and the reported
    score/Hessian remain on the original design.
    """

    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    offset = np.asarray(offset, dtype=float)
    # Scale columns before IRLS.  The source weather columns have very
    # different magnitudes from treatment-coded fixed effects, and solving the
    # unscaled normal equations can stop at a false stationary point in a
    # minimal numpy/scipy environment.  Scaling changes no fitted means.
    scale = np.sqrt(np.sum(X * X, axis=0))
    scale[~np.isfinite(scale) | (scale <= 0)] = 1.0
    Xs = X / scale
    # A log-rate least-squares start is stable for heterogeneous exposures.
    rate = np.maximum(y, 0.1) / np.maximum(np.exp(np.clip(offset, -700, 700)), 1e-300)
    start = np.log(rate)
    theta, *_ = np.linalg.lstsq(Xs, start, rcond=None)
    theta = np.asarray(theta, dtype=float)
    total = max(float(np.sum(y)), 1.0)

    def objective(b):
        eta = np.clip(offset + Xs @ b, -50.0, 50.0)
        mu = np.exp(eta)
        return float(np.sum(mu - y * eta) / total)

    def gradient(b):
        eta = np.clip(offset + Xs @ b, -50.0, 50.0)
        mu = np.exp(eta)
        return Xs.T @ (mu - y) / total

    def hessian(b):
        eta = np.clip(offset + Xs @ b, -50.0, 50.0)
        mu = np.exp(eta)
        return Xs.T @ (mu[:, None] * Xs) / total

    try:
        opt = minimize(
            objective,
            theta,
            jac=gradient,
            hess=hessian,
            method="trust-exact",
            options={"maxiter": maxiter, "gtol": max(tol, 1e-12)},
        )
    except Exception:
        opt = minimize(
            objective,
            theta,
            jac=gradient,
            method="L-BFGS-B",
            options={"maxiter": maxiter * 10, "ftol": 1e-15, "gtol": max(tol, 1e-8), "maxls": 100},
        )
    # L-BFGS-B can report the iteration limit despite a numerically negligible
    # score.  The score criterion is the reproducible convergence gate.
    score_ok = bool(np.max(np.abs(gradient(opt.x))) <= max(1e-7, tol * 10))
    return np.asarray(opt.x, dtype=float) / scale, bool(opt.success or score_ok), int(getattr(opt, "nit", maxiter))


def _poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    part = np.where(y > 0, y * np.log(np.maximum(y, 1e-300) / np.maximum(mu, 1e-300)) - (y - mu), -(y - mu))
    return float(2.0 * np.sum(part))


def fit_ols(
    y: Sequence[float],
    X: np.ndarray,
    names: Sequence[str],
    clusters: Iterable,
    *,
    model_id: str = "OLS",
) -> dict:
    """OLS solved by QR/lstsq with the public province-cluster CR1 formula."""

    y_arr = np.asarray(y, dtype=float)
    X_arr = np.asarray(X, dtype=float)
    n, p = X_arr.shape
    rank = int(np.linalg.matrix_rank(X_arr))
    if rank != p:
        raise np.linalg.LinAlgError(f"design rank deficient: {rank}/{p}")
    beta, _, _, _ = np.linalg.lstsq(X_arr, y_arr, rcond=None)
    resid = y_arr - X_arr @ beta
    bread = np.linalg.inv(X_arr.T @ X_arr)
    scores = X_arr * resid[:, None]
    cov, cmeta = _cluster_cr1(scores, clusters, bread, rank)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    labels = np.asarray(pd.Series(clusters).astype(str))
    G = int(pd.unique(labels).size)
    df = G - 1
    critical = float(stats.t.ppf(0.975, df))
    tval = np.divide(beta, se, out=np.full(p, np.nan), where=se > 0)
    pval = 2 * stats.t.sf(np.abs(tval), df)
    return {
        "model_id": model_id,
        "beta": beta,
        "covariance": cov,
        "se": se,
        "ci_low": beta - critical * se,
        "ci_high": beta + critical * se,
        "p_value": pval,
        "names": list(names),
        "n": n,
        "clusters": G,
        "df": df,
        "rank": rank,
        "dimension": p,
        "critical_t": critical,
        "status": "estimated",
        "covariance_method": "OLS cluster CR1 sandwich; t(G-1)",
        "covariance_meta": cmeta,
        "residuals": resid,
        "rss": float(np.sum(resid**2)),
    }


def result_rows(fit: Mapping, *, term_types: Mapping[str, str] | None = None) -> list[dict]:
    term_types = term_types or {}
    rows = []
    for i, name in enumerate(fit["names"]):
        rows.append(
            {
                "model_id": fit.get("model_id", ""),
                "term": name,
                "term_type": term_types.get(name, "regressor"),
                "estimate": fit["beta"][i],
                "se": fit["se"][i],
                "ci_low": fit["ci_low"][i],
                "ci_high": fit["ci_high"][i],
                "p_value": fit["p_value"][i],
                "n": fit["n"],
                "clusters": fit["clusters"],
                "df": fit["df"],
                "rank": fit["rank"],
                "design_dimension": fit["dimension"],
                "status": fit.get("status", "estimated"),
                "covariance_method": fit.get("covariance_method", ""),
            }
        )
    return rows


def covariance_rows(fit: Mapping, *, parameterization: str = "fitted_design") -> pd.DataFrame:
    cov = np.asarray(fit["covariance"], dtype=float)
    names = list(fit["names"])
    return pd.DataFrame(
        [
            {
                "model_id": fit.get("model_id", ""),
                "parameterization": parameterization,
                "term_i": names[i],
                "term_j": names[j],
                "covariance": cov[i, j],
                "n": fit["n"],
                "clusters": fit["clusters"],
                "df": fit["df"],
                "rank": fit["rank"],
                "status": fit.get("status", "estimated"),
            }
            for i in range(len(names))
            for j in range(len(names))
        ]
    )


def safe_write(frame: pd.DataFrame, path) -> None:
    """Write a result table to its requested output path."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False, encoding="utf-8")

