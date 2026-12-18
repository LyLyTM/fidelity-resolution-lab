"""Fidelity-Resolution Principle: toy simulation (arXiv:2612.24328).

Stylised trajectory of length H.  Step t makes a true causal contribution
c_t ~ N(0, sigma_c^2) to the return; the episode also carries outcome noise
eps ~ N(0, sigma_eps^2).  The true per-step advantage is A_t = c_t.

A critic estimates the remaining value with error e_t (e_H = 0, terminal
known).  GAE(lambda) credit:

    delta_t = c_t + gamma * e_{t+1} - e_t        (eps added to last delta)
    Ahat_t(lambda) = sum_l (gamma*lambda)^l delta_{t+l}

lambda = 0 is fine (per-step, critic-driven) credit; lambda -> 1 is coarse
outcome-level credit that barely uses the critic.  Critic fidelity rho is
corr(Vhat, V):  sigma_e^2 = sigma_V^2 (1 - rho^2) / rho^2.

Error structure matters at two levels:
  * within a trajectory (iid / AR(1) / constant e_t) -- differencing in
    delta_t means temporally persistent error partially cancels;
  * across a training batch (fresh noise per episode vs the same critic
    function error for the same state/cluster in every episode) -- only
    fresh noise averages out over the batch.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- fidelity

def sigma_e_from_rho(rho: float, sigma_v: float = 8.0) -> float:
    """Critic error std implied by fidelity rho = corr(Vhat, V)."""
    if not 0.0 < rho <= 1.0:
        raise ValueError("rho in (0, 1]")
    return sigma_v * np.sqrt((1.0 - rho**2) / rho**2)


def rho_from_sigma_e(sigma_e: float, sigma_v: float = 8.0) -> float:
    return float(sigma_v / np.sqrt(sigma_v**2 + sigma_e**2))


# ------------------------------------------------- analytic advantage MSE

def _e_cov(h: int, sigma_e: float, structure: str, phi: float) -> np.ndarray:
    if structure == "iid":
        return sigma_e**2 * np.eye(h)
    if structure == "ar1":
        idx = np.arange(h)
        return sigma_e**2 * phi ** np.abs(idx[:, None] - idx[None, :])
    if structure == "constant":
        return sigma_e**2 * np.ones((h, h))
    raise ValueError(structure)


def advantage_mse(lam: float, rho: float, h: int = 64, sigma_c: float = 1.0,
                  sigma_eps: float = 2.0, sigma_v: float | None = None,
                  structure: str = "iid", phi: float = 0.9,
                  gamma: float = 1.0, t: int | None = None) -> float:
    """Exact MSE of Ahat_t(lambda) vs c_t, averaged over t unless t given.

    Error = sum_{l>=1} (gamma lam)^l c_{t+l} + (gamma lam)^(H-1-t) eps
            + w_e . e,  w_e[t] = -1, w_e[t+m] = gamma (gamma lam)^(m-1)
            - (gamma lam)^m  for 1 <= m <= H-1-t.
    sigma_v defaults to 0.375*sqrt(h)*sigma_c (=3 at h=64: value varies
    across states by less than the full remaining-return scale).
    Note lambda=1 GAE still subtracts the critic baseline e_t, so it does
    not coincide with critic-free outcome credit.
    """
    if sigma_v is None:
        sigma_v = 0.375 * np.sqrt(h) * sigma_c
    sigma_e = sigma_e_from_rho(rho, sigma_v)
    cov = _e_cov(h, sigma_e, structure, phi)
    gl = gamma * lam
    idx = np.arange(h)
    m = idx[None, :] - idx[:, None]          # m = column - row step offset
    w = np.where(m == 0, -1.0,
                 np.where(m >= 1, gamma * gl ** np.maximum(m - 1, 0) - gl ** np.maximum(m, 0), 0.0))
    n = h - 1 - idx                          # steps after t
    if gl >= 1.0:
        leak = sigma_c**2 * n + sigma_eps**2
    else:
        leak = (sigma_c**2 * gl**2 * (1 - gl ** (2 * n)) / (1 - gl**2)
                + gl ** (2 * n) * sigma_eps**2)
    per_t = leak + np.einsum("ij,jk,ik->i", w, cov, w)
    return float(per_t[t]) if t is not None else float(np.mean(per_t))


def outcome_mse(h: int = 64, sigma_c: float = 1.0,
                sigma_eps: float = 2.0) -> float:
    """MSE of outcome-level credit (full return assigned to every step)."""
    return (h - 1) * sigma_c**2 + sigma_eps**2


def chunk_mse(m: int, sigma_c: float = 1.0) -> float:
    """Critic-free chunked credit: sum of contributions in a length-m chunk
    assigned to each step in it.  MSE = (m - 1) sigma_c^2."""
    return (m - 1) * sigma_c**2


def optimal_lambda(rho: float, grid: np.ndarray | None = None,
                   **kw) -> tuple[float, float]:
    grid = np.linspace(0.0, 1.0, 101) if grid is None else grid
    mses = [advantage_mse(l, rho, **kw) for l in grid]
    i = int(np.argmin(mses))
    return float(grid[i]), float(mses[i])


def crossover_rho(lam: float = 0.0, lo: float = 0.01, hi: float = 0.999,
                  **kw) -> float:
    """Fidelity where GAE(lam) advantage MSE equals outcome-level MSE."""
    target = outcome_mse(h=kw.get("h", 64), sigma_c=kw.get("sigma_c", 1.0),
                         sigma_eps=kw.get("sigma_eps", 2.0))
    if advantage_mse(lam, hi, **kw) > target:
        return float("nan")  # never beats outcome even at rho -> 1
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if advantage_mse(lam, mid, **kw) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def adaptive_lambda_mse(rho_profile: np.ndarray, h: int = 64,
                        grid: np.ndarray | None = None,
                        **kw) -> tuple[float, float, np.ndarray]:
    """Per-step lambda_t matched to local fidelity vs best uniform lambda.

    Returns (adaptive MSE, uniform MSE, lambda_t).  MSE_t uses the local
    sigma_e at step t for the whole error vector (stylised: fidelity is a
    property of the region of state space the trajectory is in).
    """
    grid = np.linspace(0.0, 1.0, 26) if grid is None else grid
    lam_t = np.zeros(h)
    adapt = 0.0
    for t in range(h):
        mses = [advantage_mse(l, rho_profile[t], h=h, t=t, **kw)
                for l in grid]
        i = int(np.argmin(mses))
        lam_t[t], adapt = grid[i], adapt + mses[i]
    uniform = min(np.mean([advantage_mse(l, rho_profile[t], h=h, t=t, **kw)
                           for t in range(h)]) for l in grid)
    return adapt / h, float(uniform), lam_t


# ------------------------------------------------------- batch gradient MC

def _gae(delta: np.ndarray, lam: float) -> np.ndarray:
    """GAE along last axis via backward recursion."""
    out = np.empty_like(delta)
    acc = np.zeros(delta.shape[:-1])
    for t in range(delta.shape[-1] - 1, -1, -1):
        acc = delta[..., t] + lam * acc
        out[..., t] = acc
    return out


def gradient_error_components(lam: float, structure: str, n_batch: int = 64,
                              h: int = 64, sigma_c: float = 1.0,
                              sigma_eps: float = 2.0, n_clusters: int = 8, score_share: float = 0.05,
                              reps: int = 400, seed: int = 0
                              ) -> tuple[np.ndarray, np.ndarray]:
    """Per-replicate batch-gradient error split as a + sigma_e * b.

    Gradient estimate g = mean over batch/steps of Ahat_t * s_t with score
    s_t ~ N(0, 1); truth uses A_t = c_t.  `a` is the error with a perfect
    critic (future-contribution leakage + outcome noise), `b` the error per
    unit sigma_e from critic error under the given structure:

      random     e fresh per (episode, step): averages over batch and steps
      persistent e_t same in every episode (same critic, same state):
                 averages over steps only, not over the batch
      cluster    e shared per state cluster across episodes and steps:
                 averages over clusters only
      outcome    no critic at all (b = 0, a = outcome-credit error)
    """
    rng = np.random.default_rng(seed)
    c = rng.normal(0, sigma_c, (reps, n_batch, h))
    # score vectors: a state-dependent component shared across episodes
    # (same state -> similar score direction) plus fresh per-episode part.
    # Persistent critic error only fails to average out through the shared
    # component; with score_share=0 it averages like fresh noise.
    s = (np.sqrt(score_share) * rng.normal(0, 1, (reps, 1, h))
         + np.sqrt(1 - score_share) * rng.normal(0, 1, (reps, n_batch, h)))
    eps = rng.normal(0, sigma_eps, (reps, n_batch, 1))

    def grad(ahat: np.ndarray) -> np.ndarray:
        return np.mean(ahat * s, axis=(1, 2))

    g_true = grad(c)
    if structure == "outcome":
        ahat = np.sum(c, axis=2, keepdims=True) + eps
        return grad(np.broadcast_to(ahat, c.shape)) - g_true, np.zeros(reps)

    delta_c = c.copy()
    delta_c[:, :, -1] += eps[:, :, 0]
    a = grad(_gae(delta_c, lam)) - g_true

    if structure == "random":
        z = rng.normal(0, 1, (reps, n_batch, h))
    elif structure == "persistent":
        z = np.broadcast_to(rng.normal(0, 1, (reps, 1, h)), c.shape)
    elif structure == "cluster":
        cl = rng.normal(0, 1, (reps, 1, n_clusters))
        z = np.broadcast_to(cl[:, :, np.arange(h) % n_clusters], c.shape)
    else:
        raise ValueError(structure)
    delta_z = np.empty_like(c)
    delta_z[:, :, :-1] = z[:, :, 1:] - z[:, :, :-1]
    delta_z[:, :, -1] = -z[:, :, -1]
    b = grad(_gae(delta_z, lam))
    return a, b


def gradient_mse(lam: float, rho: float, structure: str,
                 sigma_v: float | None = None, **kw) -> float:
    if sigma_v is None:
        sigma_v = 0.375 * np.sqrt(kw.get('h', 64)) * kw.get('sigma_c', 1.0)
    a, b = gradient_error_components(lam, structure, **kw)
    err = a + sigma_e_from_rho(rho, sigma_v) * b
    return float(np.mean(err**2))


def gradient_crossover_rho(lam: float, structure: str,
                           sigma_v: float | None = None, **kw) -> float:
    if sigma_v is None:
        sigma_v = 0.375 * np.sqrt(kw.get('h', 64)) * kw.get('sigma_c', 1.0)
    """Fidelity where batch-gradient MSE of GAE(lam) equals outcome credit."""
    a_out, _ = gradient_error_components(lam, "outcome", **kw)
    target = float(np.mean(a_out**2))
    a, b = gradient_error_components(lam, structure, **kw)
    # mean((a + x b)^2) = target  ->  quadratic in x = sigma_e
    qa, qb, qc = np.mean(b**2), 2 * np.mean(a * b), np.mean(a**2) - target
    if qa == 0:
        return float("nan")
    disc = qb**2 - 4 * qa * qc
    if disc < 0:
        return float("nan")
    roots = [(-qb + np.sqrt(disc)) / (2 * qa), (-qb - np.sqrt(disc)) / (2 * qa)]
    pos = [r for r in roots if r > 0]
    if not pos:
        return float("nan")
    return rho_from_sigma_e(min(pos), sigma_v)


# ------------------------------------------------------------ overfit critic

def overfit_critic(kappa: float, h: int = 64, sigma_c: float = 1.0,
                   sigma_eps: float = 2.0, reps: int = 20000,
                   seed: int = 1) -> dict:
    """Critic trained on the same trajectories it scores.

    Vhat_t = kappa * (realised remaining return R_t) + noise, i.e. the
    critic memorised a fraction kappa of the training returns.  In-sample
    it looks faithful (small |Vhat - R|); on fresh trajectories the
    memorised part is pure error with std ~ kappa * sqrt(H-t), and
    lambda=0 credit inherits that.  Returns apparent sigma_e = std(Vhat-R)
    and lambda=0 advantage MSE, in-sample vs fresh.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for label, fresh in (("in_sample", False), ("fresh", True)):
        c = rng.normal(0, sigma_c, (reps, h))
        eps = rng.normal(0, sigma_eps, reps)
        remaining = np.cumsum(c[:, ::-1], axis=1)[:, ::-1] + eps[:, None]
        noise = rng.normal(0, 1, (reps, h))
        e = kappa * remaining + np.sqrt(max(0.0, 1 - kappa**2)) * noise
        if fresh:
            # state lookup retrieves a different stored trajectory at each
            # step, so the memorised returns no longer telescope in delta_t
            for tt in range(h):
                e[:, tt] = (kappa * remaining[rng.permutation(reps), tt]
                            + np.sqrt(max(0.0, 1 - kappa**2)) * noise[:, tt])
            c = rng.normal(0, sigma_c, (reps, h))
            eps = rng.normal(0, sigma_eps, reps)
            remaining = np.cumsum(c[:, ::-1], axis=1)[:, ::-1] + eps[:, None]
        out[f"{label}_apparent_sigma_e"] = float(np.std(e - remaining))
        delta = c.copy()
        delta[:, :-1] += e[:, 1:] - e[:, :-1]
        delta[:, -1] += eps - e[:, -1]
        out[f"{label}_lam0_mse"] = float(np.mean((delta - c) ** 2))
    return out
