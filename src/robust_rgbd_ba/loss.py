"""No-curvature Huber loss for SciPy ``least_squares``.

SciPy's built-in ``loss="huber"`` supplies the second derivative
``rho''`` to its robust-loss transform (the Triggs curvature
correction).  For Huber, ``q = rho' + 2 z rho''`` is identically zero
in the linear region, so the transform divides by a floor-clamped
``sqrt(q)`` and inflates the transformed residual to order
``c / sqrt(eps)``.  With the iterative LSMR trust-region solver the
relative stopping test can then be satisfied before any useful
iteration, and optimisation stagnates far from the optimum.

The loss below returns exactly the same ``rho`` and ``rho'`` as
SciPy's Huber -- the objective and its gradient are unchanged -- but
reports ``rho'' = 0``.  This is the first-derivative (IRLS-style)
weighting used by g2o/GTSAM-style backends, expressed as a drop-in
SciPy loss callable.
"""
import numpy as np

EPS = np.finfo(float).eps


def huber_no_curvature(z):
    """SciPy loss callable: Huber with the curvature term removed.

    Parameters
    ----------
    z : ndarray
        Squared scaled residuals, ``z = (f / f_scale) ** 2``, as passed
        by :func:`scipy.optimize.least_squares`.

    Returns
    -------
    ndarray, shape (3, len(z))
        ``rho``, ``rho'`` identical to SciPy's ``"huber"`` loss and
        ``rho'' = 0``.
    """
    z = np.asarray(z, dtype=float)
    rho = np.empty((3, z.size))
    quadratic = z <= 1.0
    rho[0, quadratic] = z[quadratic]
    rho[0, ~quadratic] = 2.0 * np.sqrt(z[~quadratic]) - 1.0
    rho[1, quadratic] = 1.0
    rho[1, ~quadratic] = z[~quadratic] ** -0.5
    rho[2] = 0.0
    return rho


def huber_objective(r, c=2.0):
    """Huber objective ``sum rho_c(r)`` (not scaled by 1/2 conventions
    of SciPy's ``cost``; this is the plain sum used in the paper)."""
    r = np.asarray(r, dtype=float)
    a = np.abs(r)
    return float(np.sum(np.where(a <= c, 0.5 * r**2, c * a - 0.5 * c * c)))


def huber_gradient(jac, r, c=2.0):
    """Exact gradient ``J^T psi(r)`` of :func:`huber_objective`."""
    r = np.asarray(r, dtype=float)
    w = np.minimum(1.0, c / np.maximum(np.abs(r), 1e-300))
    return jac.T @ (w * r)


def stagnation_diagnostic(jac, r, c=2.0, atol=1e-6):
    """Predict LSMR early termination under native Huber.

    Returns the number/fraction of floor-clamped residuals, the
    transformed-residual inflation ``||r_tilde|| / ||r||``, and
    ``D = ||g|| / (||A|| ||r_tilde||)``.  ``D / atol <= 1`` means the
    LSMR relative stopping test is already satisfied at this point,
    before any useful iteration.
    """
    jac = np.asarray(jac, dtype=float)
    r = np.asarray(r, dtype=float)
    z = (r / c) ** 2
    rho_p = np.where(z <= 1.0, 1.0, 1.0 / np.sqrt(np.maximum(z, 1e-300)))
    q = np.where(z <= 1.0, 1.0, 0.0)  # Huber curvature factor
    q_clamped = np.maximum(q, EPS)
    r_tilde = rho_p * r / np.sqrt(q_clamped)
    a_tilde = np.sqrt(q_clamped)[:, None] * jac
    g = huber_gradient(jac, r, c)
    denom = np.linalg.norm(a_tilde, 2) * np.linalg.norm(r_tilde)
    d = float(np.linalg.norm(g) / denom) if denom > 0 else float("inf")
    return {
        "n_clamped": int(np.sum(q <= EPS)),
        "clamped_fraction": float(np.mean(q <= EPS)),
        "r_tilde_norm": float(np.linalg.norm(r_tilde)),
        "r_norm": float(np.linalg.norm(r)),
        "inflation": float(np.linalg.norm(r_tilde) / max(np.linalg.norm(r), 1e-300)),
        "D": d,
        "D_over_atol": d / atol,
    }


def huber_b_single_no_curvature(n_uv_rows):
    """Loss-B single-row no-curvature callable (paper, supplement).

    Residual rows are ``[r_uv (n_uv_rows), r_z]`` with ``f_scale=2``.
    Reprojection rows use the separated threshold 8 px, depth rows
    the common threshold 2 (normalised units); ``rho'' = 0``
    everywhere.  This is objective/gradient-equivalent to the
    16-replicated-row native representation of loss B.
    """
    def loss(z):
        z = np.asarray(z, dtype=float)
        rho = np.empty((3, z.size))
        sq = np.sqrt(z)
        uv = np.zeros(z.size, dtype=bool)
        uv[:n_uv_rows] = True
        m = uv & (z <= 16.0)          # |r_uv| <= 8 px
        rho[0, m] = z[m]
        rho[1, m] = 1.0
        m = uv & (z > 16.0)
        rho[0, m] = 8.0 * sq[m] - 16.0
        rho[1, m] = 4.0 / sq[m]
        m = (~uv) & (z <= 1.0)
        rho[0, m] = z[m]
        rho[1, m] = 1.0
        m = (~uv) & (z > 1.0)
        rho[0, m] = 2.0 * sq[m] - 1.0
        rho[1, m] = z[m] ** -0.5
        rho[2] = 0.0
        return rho
    return loss
