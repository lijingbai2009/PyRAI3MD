"""Numerical kernels and records for crossing searches (MECI/MECP).

The kernel functions are pure array operations so their behaviour can be
tested without a calculator or a PyRAIState.  The optimizer owns the state
machine and the workflow owns geometry moves and evaluation budgets.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass
class GeometrySnapshot:
    """The evaluated geometry needed to restore a point exactly."""

    atoms: Any
    coordinates: np.ndarray
    updates: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CrossingObservation:
    """One valid electronic evaluation of the crossing pair."""

    eval_id: int
    stage: str
    requested: str
    gap: float
    mean_energy: float
    energies: Tuple[float, float]
    gradients: Tuple[np.ndarray, np.ndarray]
    mean_gradient: np.ndarray
    gap_direction: np.ndarray
    coupling_direction: Optional[np.ndarray]
    active_gradient: np.ndarray
    active_gap: np.ndarray
    active_coupling: Optional[np.ndarray]
    effective_gradient: np.ndarray
    residual: np.ndarray
    directions: Tuple[str, ...]
    direction_rows: Tuple[np.ndarray, ...]
    drop_reasons: Tuple[Tuple[str, str], ...]
    rank: int
    gap_norm: float
    coupling_norm: Optional[float]
    seam_rms: float
    seam_max: float
    S: float
    Q: float
    active_components: int
    geometry: GeometrySnapshot
    radius_before: float
    radius_after: float
    event: str = 'evaluation'
    state_identity: Optional[Any] = None
    raw_parts: Dict[str, Any] = field(default_factory=dict)


class CrossingStageFailure(RuntimeError):
    """A stage cannot propose a valid step and must hand off or stop."""


@dataclass
class CrossingAction:
    """What the workflow should do after observing one evaluation."""

    kind: str
    event: str = 'step'
    reason: str = ''
    target_eval_id: Optional[int] = None
    stage: Optional[str] = None
    radius: Optional[float] = None


def scores(c, r, gap_tol, grms_tol, gmax_tol, count=None):
    """Return the radius score S and the ranking score Q."""
    residual = np.asarray(r, dtype=np.float64).reshape(-1)
    if (not residual.size or not np.isfinite(residual).all()
            or not np.isfinite(c)):
        raise ValueError("invalid crossing residual")
    denominator = max(int(count if count is not None else residual.size), 1)
    a = abs(float(c)) / float(gap_tol)
    b = np.sqrt(float(np.sum(residual * residual)) / denominator) / float(grms_tol)
    c_max = float(np.max(np.abs(residual))) / float(gmax_tol)
    return float(np.hypot(a, b)), float(max(a, b, c_max))


def resize_with_reason(radius, old, new, step_norm, lo=1.0e-4, hi=0.5):
    """Apply the residual trust-radius rule and say why."""
    if old is None:
        return float(radius), 'baseline'
    if new > 1.25 * old:
        return float(max(lo, 0.5 * radius)), 'shrink_residual'
    if new < old and step_norm >= 0.99 * radius:
        return float(min(hi, 1.5 * radius)), 'grow_residual'
    return float(radius), 'hold'


def resize(radius, old, new, step_norm, lo=1.0e-4, hi=0.5):
    return resize_with_reason(radius, old, new, step_norm, lo, hi)[0]


def stalled(q, radii, steps, window=8, lo=1.0e-4):
    if min(len(q), len(radii), len(steps)) < window:
        return False
    window = int(window)
    values = np.asarray(q[-window:], dtype=np.float64)
    half = window // 2
    plateau = float(np.min(values[half:])) >= 0.95 * float(np.min(values[:half]))
    tiny = (max(radii[-half:]) <= 2.0 * lo
            or float(np.median(steps[-half:])) <= 5.0 * lo)
    return bool(values[-1] > 1.0 and plateau and tiny)


def recovery_plan(recent_gaps, best_gap, best_q, plateau, used,
                  initial, good_radius=None, enabled=True, limit=2,
                  tol=1.0e-5, near=10.0, lo=1.0e-4, hi=0.5):
    """Choose continue / plateau / reopened / stalled and a restore target."""
    recent = list(recent_gaps)
    low = abs(float(best_gap["gap"])) if best_gap else None
    edge = None if low is None else max(near * tol, 5.0 * low)
    reopened = bool(
        low is not None and low <= near * tol and len(recent) >= 2
        and edge is not None
        and all(abs(float(c)) > edge for c in recent[-2:]))
    if not (reopened or plateau):
        return "continue", None, None
    if not enabled or used >= limit:
        return "stalled", None, None
    target = best_gap if reopened else best_q
    if not target:
        return "stalled", None, None
    trial = initial / 4.0 if good_radius is None else good_radius / 2.0
    radius = float(np.clip(min(initial, max(10.0 * lo, trial)), lo, hi))
    return ("reopened" if reopened else "plateau"), target["eval_id"], radius


def baeka_parts(mean_e, m, c, d, alpha=0.02):
    t = abs(float(c))
    p = t * t / (t + float(alpha))
    dp = np.sign(c) * t * (t + 2.0 * float(alpha)) / (t + float(alpha)) ** 2
    return float(mean_e), np.asarray(m, dtype=np.float64).copy(), p, dp * np.asarray(d, dtype=np.float64)


def at_sigma(parts, sigma):
    e, m, p, dp = parts
    return float(e) + float(sigma) * float(p), m + float(sigma) * dp


def baeka_update(prev, cur, c, d, sigma, jumps, index,
                 ftol, gtol, gap_tol, delta=0.025):
    vector = np.asarray(d, dtype=np.float64)
    n = float(np.linalg.norm(vector))
    if n <= 1.0e-12:
        raise ValueError("undefined gap direction")
    x = vector / n
    f, g = at_sigma(cur, sigma)
    par = float(x @ g) * x
    rms = lambda value: float(np.sqrt(np.mean(np.asarray(value, dtype=np.float64) ** 2)))
    previous = at_sigma(prev, sigma) if prev is not None else None
    local = (previous is not None
             and abs(f - previous[0]) <= float(ftol)
             and rms(par) / float(sigma) <= float(gtol)
             and rms(g - par) <= float(gtol))
    if not local:
        return "step", float(sigma) + float(delta), int(index)
    if abs(float(c)) <= float(gap_tol):
        return "candidate", float(sigma), int(index)
    if index >= len(jumps):
        return "exhausted", float(sigma), int(index)
    return "jump", float(sigma) + float(jumps[int(index)]), int(index) + 1


def ubp(m, d, c, old=None, weight=1.0, tol=1.0e-12):
    m = np.asarray(m, dtype=np.float64)
    vector = np.asarray(d, dtype=np.float64)
    n = float(np.linalg.norm(vector))
    if n <= tol:
        raise ValueError("undefined gap direction")
    x = vector / n
    v = np.zeros_like(x)
    if old is not None:
        x0, y0 = old
        v = float(x0 @ x) * y0 - float(y0 @ x) * x0
    seed = float(np.linalg.norm(v)) <= tol
    if seed:
        v = m.copy()
    v = v - float(x @ v) * x
    nv = float(np.linalg.norm(v))
    floor = max(tol, 1.0e-10 * float(np.linalg.norm(m)) if seed else tol)
    if nv <= floor:
        return None, None, "degenerate"
    y = v / nv
    residual = m - float(x @ m) * x - float(y @ m) * y
    return residual + 2.0 * float(weight) * float(c) * x / n, (x, y), ("seed" if seed else "rotate")


def sqp_step(B, m, d, c, radius, h=None, rtol=1.0e-10):
    """Single/double constraint SQP step, clipped to the radius."""
    A = np.column_stack([np.asarray(d, dtype=np.float64)]
                        if h is None else [np.asarray(d, dtype=np.float64),
                                           np.asarray(h, dtype=np.float64)])
    scale = np.linalg.norm(A, axis=0)
    if not np.isfinite(scale).all() or float(np.min(scale)) <= 1.0e-12:
        raise ValueError("zero or invalid constraint")
    U = A / scale
    sv = np.linalg.svd(U, compute_uv=False)
    k = U.shape[1]
    if sv.size < k or sv[-1] <= float(rtol) * sv[0]:
        raise ValueError("rank deficient branching plane")
    b = np.zeros(k)
    b[0] = -float(c)
    rhs = b / scale
    try:
        L = np.linalg.cholesky(np.asarray(B, dtype=np.float64))
        def solve_b(values):
            return np.linalg.solve(L.T, np.linalg.solve(L, values))
        inverse_m = solve_b(-np.asarray(m, dtype=np.float64))
        inverse_a = solve_b(-U)
        schur = U.T @ inverse_a
        rhs_schur = rhs - U.T @ inverse_m
        mu = np.linalg.solve(schur, rhs_schur)
        p = inverse_m + inverse_a @ mu
    except np.linalg.LinAlgError:
        K = np.block([[np.asarray(B, dtype=np.float64), U],
                      [U.T, np.zeros((k, k))]])
        z = np.linalg.solve(K, np.r_[-np.asarray(m, dtype=np.float64), rhs])
        p = z[:-k]
        mu = z[-k:]
    if not np.isfinite(p).all() or not np.isfinite(mu).all():
        raise ValueError("nonfinite KKT solution")
    step_norm = float(np.linalg.norm(p))
    fraction = min(1.0, float(radius) / max(step_norm, 1.0e-30))
    return fraction * p, mu / scale, fraction


def damped_bfgs_update(B, s, y, curvature_damping=0.2):
    """BFGS direct-Hessian update with Powell damping."""
    matrix = np.asarray(B, dtype=np.float64)
    step = np.asarray(s, dtype=np.float64)
    change = np.asarray(y, dtype=np.float64)
    Bs = matrix @ step
    sBs = float(step @ Bs)
    sy = float(step @ change)
    if sBs <= 1.0e-14 or sy <= curvature_damping * sBs:
        if sBs <= 1.0e-14:
            return matrix, False
        denominator = sBs - sy
        if abs(denominator) <= 1.0e-14:
            return matrix, False
        theta = (1.0 - curvature_damping) * sBs / denominator
        change = theta * change + (1.0 - theta) * Bs
        sy = float(step @ change)
    if sy <= 1.0e-14:
        return matrix, False
    Bs = matrix @ step
    updated = (matrix - np.outer(Bs, Bs) / float(step @ Bs)
               + np.outer(change, change) / sy)
    return 0.5 * (updated + updated.T), True


def choose_stage(method, search, embedded, nac, current=None, event=None,
                 visited=(), switch=True, left=2):
    if search != "auto":
        return search
    free = ("baeka", "ubp") if embedded else ("ubp", "baeka")
    if current is None:
        if method == "mecp":
            return "sqp"
        return "projected" if nac else free[0]
    if not switch or left <= 0:
        return current
    if event == "ready" and current == "projected" and method == "meci" and nac:
        targets = ("sqp",)
    elif event in ("exhausted", "rank_loss", "repeated_stall",
                   "solver_failed", "reopened"):
        targets = ("projected",) if method == "mecp" else free
    else:
        return current
    return next((item for item in targets
                 if item != current and item not in visited), current)
