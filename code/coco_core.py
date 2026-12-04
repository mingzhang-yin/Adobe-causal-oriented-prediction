#!/usr/bin/env python3

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class CocoFitResult:
    alpha: np.ndarray
    objective: float
    coco_term: float
    risk_term: float
    eq20_term: float
    iterations: int
    optimizer: str
    diagnostics: dict[str, float | int | str]


def build_environments(X: np.ndarray, y: np.ndarray, countries: Sequence[str]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    envs: list[tuple[str, np.ndarray, np.ndarray]] = []
    countries = np.asarray(countries)
    seen = []
    for country in countries:
        country_str = str(country)
        if country_str not in seen:
            seen.append(country_str)
    for country in seen:
        mask = countries.astype(str) == country
        envs.append((country, np.asarray(X[mask], dtype=float), np.asarray(y[mask], dtype=float)))
    return envs


def _effective_alpha(alpha: np.ndarray, known_exogenous_idx: Sequence[int], use_known_exogenous: bool) -> np.ndarray:
    effective = np.asarray(alpha, dtype=float).copy()
    if use_known_exogenous and known_exogenous_idx:
        effective[np.asarray(list(known_exogenous_idx), dtype=int)] = 1.0
    return effective


def eq15_terms(
    environments: Sequence[tuple[str, np.ndarray, np.ndarray]],
    alpha: np.ndarray,
    *,
    lambda_r: float,
    eq20_weight: float,
    known_exogenous_idx: Sequence[int] = (),
    use_known_exogenous: bool = True,
) -> tuple[float, float, float, float]:
    alpha = np.asarray(alpha, dtype=float)
    alpha_effective = _effective_alpha(alpha, known_exogenous_idx, use_known_exogenous)

    coco_total = 0.0
    risk_total = 0.0
    eq20_total = 0.0
    for _, X_e, y_e in environments:
        resid = X_e @ alpha - y_e
        grad = (X_e.T @ resid) / X_e.shape[0]
        coco_e = math.sqrt(float(np.sum((grad * alpha_effective) ** 2)) + 1e-12)
        risk_e = 0.5 * float(np.mean(resid ** 2))
        eq20_e = float(np.sum(grad * alpha_effective) ** 2)
        coco_total += coco_e
        risk_total += risk_e
        eq20_total += eq20_e

    n_env = len(environments)
    coco_term = coco_total / n_env
    risk_term = risk_total / n_env
    eq20_term = eq20_total / n_env
    objective = coco_term + lambda_r * risk_term + eq20_weight * eq20_term
    return objective, coco_term, risk_term, eq20_term


def erm_initialization(environments: Sequence[tuple[str, np.ndarray, np.ndarray]]) -> np.ndarray:
    X_all = np.vstack([X_e for _, X_e, _ in environments])
    y_all = np.concatenate([y_e for _, _, y_e in environments])
    alpha, _, _, _ = np.linalg.lstsq(X_all, y_all, rcond=None)
    return np.asarray(alpha, dtype=float)


def environment_moments(
    environments: Sequence[tuple[str, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gram = np.stack([(X_e.T @ X_e) / len(y_e) for _, X_e, y_e in environments])
    cross = np.stack([(X_e.T @ y_e) / len(y_e) for _, X_e, y_e in environments])
    y_squared = np.asarray([np.mean(y_e ** 2) for _, _, y_e in environments])
    return gram, cross, y_squared


def eq15_terms_from_moments(
    moments: tuple[np.ndarray, np.ndarray, np.ndarray],
    alpha: np.ndarray,
    *,
    lambda_r: float,
    eq20_weight: float,
    known_exogenous_idx: Sequence[int] = (),
    use_known_exogenous: bool = True,
) -> tuple[float, float, float, float]:
    gram, cross, y_squared = moments
    alpha = np.asarray(alpha, dtype=float)
    effective = _effective_alpha(alpha, known_exogenous_idx, use_known_exogenous)
    gradients = gram @ alpha - cross
    weighted_gradients = gradients * effective
    coco_term = float(np.mean(np.sqrt(np.sum(weighted_gradients ** 2, axis=1) + 1e-12)))
    risks = 0.5 * (np.einsum("i,eij,j->e", alpha, gram, alpha) - 2.0 * (cross @ alpha) + y_squared)
    risk_term = float(np.mean(risks))
    eq20_term = float(np.mean(np.sum(weighted_gradients, axis=1) ** 2))
    objective = coco_term + lambda_r * risk_term + eq20_weight * eq20_term
    return objective, coco_term, risk_term, eq20_term


def _initial_alpha(
    environments: Sequence[tuple[str, np.ndarray, np.ndarray]],
    init: str,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = environments[0][1].shape[1]
    if init == "erm":
        return erm_initialization(environments)
    if init == "zeros":
        return np.zeros(p, dtype=float)
    if init == "random":
        return rng.normal(loc=0.0, scale=0.2, size=p)
    raise ValueError(f"Unknown init: {init}")




def fit_coco_cmaes(
    environments: Sequence[tuple[str, np.ndarray, np.ndarray]],
    *,
    lambda_r: float,
    eq20_weight: float,
    known_exogenous_idx: Sequence[int],
    use_known_exogenous: bool,
    seed: int,
    init: str,
    sigma0: float,
    maxiter: int,
    popsize: int | None,
) -> CocoFitResult:
    rng = np.random.default_rng(seed)
    xmean = _initial_alpha(environments, init=init, seed=seed)
    n_dim = xmean.shape[0]
    lam = int(popsize) if popsize is not None else int(4 + math.floor(3 * math.log(n_dim)))
    mu = lam // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights = weights / np.sum(weights)
    mueff = 1.0 / np.sum(weights ** 2)

    cc = (4.0 + mueff / n_dim) / (n_dim + 4.0 + 2.0 * mueff / n_dim)
    cs = (mueff + 2.0) / (n_dim + mueff + 5.0)
    c1 = 2.0 / ((n_dim + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((n_dim + 2.0) ** 2 + mueff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mueff - 1.0) / (n_dim + 1.0)) - 1.0) + cs
    chi_n = math.sqrt(n_dim) * (1.0 - 1.0 / (4.0 * n_dim) + 1.0 / (21.0 * (n_dim ** 2)))

    pc = np.zeros(n_dim)
    ps = np.zeros(n_dim)
    B = np.eye(n_dim)
    D = np.ones(n_dim)
    C = np.eye(n_dim)
    invsqrtC = np.eye(n_dim)
    sigma = float(sigma0)
    counteval = 0

    best_alpha = xmean.copy()
    best_objective, best_coco, best_risk, best_eq20 = eq15_terms(
        environments,
        best_alpha,
        lambda_r=lambda_r,
        eq20_weight=eq20_weight,
        known_exogenous_idx=known_exogenous_idx,
        use_known_exogenous=use_known_exogenous,
    )

    for iteration in range(1, maxiter + 1):
        arz = rng.standard_normal(size=(n_dim, lam))
        ary = B @ (D[:, None] * arz)
        arx = xmean[:, None] + sigma * ary

        values = np.empty(lam, dtype=float)
        for idx in range(lam):
            values[idx], _, _, _ = eq15_terms(
                environments,
                arx[:, idx],
                lambda_r=lambda_r,
                eq20_weight=eq20_weight,
                known_exogenous_idx=known_exogenous_idx,
                use_known_exogenous=use_known_exogenous,
            )

        counteval += lam
        order = np.argsort(values)
        if values[order[0]] < best_objective:
            best_alpha = arx[:, order[0]].copy()
            best_objective, best_coco, best_risk, best_eq20 = eq15_terms(
                environments,
                best_alpha,
                lambda_r=lambda_r,
                eq20_weight=eq20_weight,
                known_exogenous_idx=known_exogenous_idx,
                use_known_exogenous=use_known_exogenous,
            )

        x_old = xmean.copy()
        xmean = arx[:, order[:mu]] @ weights
        y_w = ary[:, order[:mu]] @ weights

        ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * mueff) * (invsqrtC @ y_w)
        norm_ps = np.linalg.norm(ps)
        denom = math.sqrt(1.0 - (1.0 - cs) ** (2.0 * counteval / lam))
        hsig = int(norm_ps / max(denom, 1e-12) / chi_n < (1.4 + 2.0 / (n_dim + 1.0)))
        pc = (1.0 - cc) * pc + hsig * math.sqrt(cc * (2.0 - cc) * mueff) * y_w

        artmp = ary[:, order[:mu]]
        delta_hsig = (1.0 - hsig) * cc * (2.0 - cc)
        weighted_cov = (artmp * weights[None, :]) @ artmp.T
        C = (1.0 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + delta_hsig * C) + cmu * weighted_cov
        sigma = sigma * math.exp((cs / damps) * (norm_ps / chi_n - 1.0))

        if iteration == 1 or iteration % max(1, n_dim // 2) == 0:
            C = np.triu(C) + np.triu(C, 1).T
            eigvals, eigvecs = np.linalg.eigh(C)
            eigvals = np.maximum(eigvals, 1e-20)
            D = np.sqrt(eigvals)
            B = eigvecs
            invsqrtC = B @ np.diag(1.0 / D) @ B.T

        if sigma < 1e-10:
            break

    diagnostics = {
        "population_size": int(lam),
        "sigma_final": float(sigma),
        "evaluations": int(counteval),
    }
    return CocoFitResult(
        alpha=best_alpha,
        objective=best_objective,
        coco_term=best_coco,
        risk_term=best_risk,
        eq20_term=best_eq20,
        iterations=int(iteration),
        optimizer="cmaes",
        diagnostics=diagnostics,
    )
