"""Minimal synthetic reproduction for Paper 1 (VM, 2026-12-29).

1-D pose graph: n=200 poses, anchor + weighted chain + inlier loop
closures (weight 10) + gross-outlier loop closures (offset +30, weight 1).
Huber c=2, budget max_nfev=130, x0=0. Conditions vary only solver/loss
interface. Jacobian copies are returned because SciPy scales J in place.
"""
import csv, json, platform
import numpy as np
import scipy
from scipy.optimize import least_squares
from scipy.sparse.linalg import lsmr

C = 2.0
EPS = np.finfo(float).eps

def build(seed=0, n_out=60, offset=30.0, n=200):
    rng = np.random.default_rng(seed)
    x_true = np.cumsum(0.05 + 0.01 * rng.standard_normal(n))
    rows, y = [], []
    r = np.zeros(n); r[0] = 10; rows.append(r); y.append(10 * x_true[0])
    for i in range(1, n):
        r = np.zeros(n); r[i] = 10; r[i-1] = -10; rows.append(r)
        y.append(10 * (x_true[i] - x_true[i-1] + 0.002 * rng.standard_normal()))
    for i in range(0, n - 50, 10):
        r = np.zeros(n); r[i+50] = 10; r[i] = -10; rows.append(r)
        y.append(10 * (x_true[i+50] - x_true[i] + 0.002 * rng.standard_normal()))
    n_in = len(rows)
    for _ in range(n_out):
        i = int(rng.integers(0, n - 50))
        r = np.zeros(n); r[i+50] = 1; r[i] = -1; rows.append(r)
        y.append(x_true[i+50] - x_true[i] + offset)
    return np.array(rows), np.array(y), x_true, n_in

def huber_obj(r, c=C):
    a = np.abs(r)
    return float(np.sum(np.where(a <= c, 0.5 * r**2, c * a - 0.5 * c * c)))

def grad(J, r, c=C):
    w = np.minimum(1.0, c / np.maximum(np.abs(r), 1e-300))
    return J.T @ (w * r)

def nocurv(z):
    rho = np.where(z <= 1, z, 2 * np.sqrt(z) - 1)
    rp = np.where(z <= 1, 1.0, 1.0 / np.sqrt(np.maximum(z, 1e-300)))
    return np.vstack([rho, rp, np.zeros_like(z)])

def diagnostic(J, r, c=C):
    """Floor-clamp diagnostic at a point, native Huber transform."""
    z = (r / c) ** 2
    rho_p = np.where(z <= 1, 1.0, 1.0 / np.sqrt(np.maximum(z, 1e-300)))
    q = np.where(z <= 1, 1.0, 0.0)  # Huber: q=1 in quadratic region, 0 in linear
    q_clamped = np.maximum(q, EPS)
    r_tilde = rho_p * r / np.sqrt(q_clamped)
    J_tilde = np.sqrt(q_clamped)[:, None] * J
    g = grad(J, r, c)
    denom = np.linalg.norm(J_tilde, 2) * np.linalg.norm(r_tilde)
    return {
        "clamped_fraction": float(np.mean(q <= EPS)),
        "n_clamped": int(np.sum(q <= EPS)),
        "r_tilde_norm": float(np.linalg.norm(r_tilde)),
        "r_norm": float(np.linalg.norm(r)),
        "inflation": float(np.linalg.norm(r_tilde) / max(np.linalg.norm(r), 1e-300)),
        "D": float(np.linalg.norm(g) / denom) if denom > 0 else float("inf"),
        "D_over_atol": float(np.linalg.norm(g) / denom / 1e-6) if denom > 0 else float("inf"),
    }

def irls_gn(J, y, x0, iters=50):
    """Independent implementation: damped GN with first-derivative weights."""
    x = x0.copy(); lam = 1e-6; f = huber_obj(J @ x - y); nfev = 1
    for _ in range(iters):
        r = J @ x - y
        w = np.minimum(1.0, C / np.maximum(np.abs(r), 1e-300))
        Jw = np.sqrt(w)[:, None] * J
        step = np.linalg.solve(Jw.T @ Jw + lam * np.eye(len(x)), -grad(J, r))
        x_new = x + step; f_new = huber_obj(J @ x_new - y); nfev += 1
        if f_new < f:
            if f - f_new < 1e-12 * max(1.0, f):
                x, f = x_new, f_new; break
            x, f = x_new, f_new; lam = max(lam * 0.3, 1e-12)
        else:
            lam *= 10
    return x, nfev

CONDITIONS = [
    ("native_trf_lsmr", dict(loss="huber", f_scale=C, method="trf", tr_solver="lsmr")),
    ("nocurv_trf_lsmr", dict(loss=nocurv, f_scale=C, method="trf", tr_solver="lsmr")),
    ("native_trf_exact", dict(loss="huber", f_scale=C, method="trf", tr_solver="exact")),
    ("native_dogbox_lsmr", dict(loss="huber", f_scale=C, method="dogbox", tr_solver="lsmr")),
    ("native_trf_lsmr_atol1e-10", dict(loss="huber", f_scale=C, method="trf", tr_solver="lsmr",
                                       tr_options=dict(atol=1e-10, btol=1e-10, conlim=1e12))),
    ("native_trf_lsmr_atol1e-12", dict(loss="huber", f_scale=C, method="trf", tr_solver="lsmr",
                                       tr_options=dict(atol=1e-12, btol=1e-12, conlim=1e12))),
    ("softl1_trf_lsmr", dict(loss="soft_l1", f_scale=C, method="trf", tr_solver="lsmr")),
]

def run_one(seed, n_out=60):
    J, y, x_true, n_in = build(seed, n_out)
    x0 = np.zeros(len(x_true))
    diag0 = diagnostic(J, J @ x0 - y)
    out = []
    for name, kw in CONDITIONS:
        res = least_squares(lambda x: J @ x - y, x0, jac=lambda x: J.copy(),
                            max_nfev=130, **kw)
        r = J @ res.x - y
        out.append(dict(seed=seed, n_out=n_out, condition=name,
                        objective=huber_obj(r), ginf=float(np.max(np.abs(grad(J, r)))),
                        nfev=int(res.nfev), status=int(res.status),
                        rmse=float(np.sqrt(np.mean((res.x - x_true) ** 2))), **diag0))
    x_irls, nfev_irls = irls_gn(J, y, x0)
    r = J @ x_irls - y
    out.append(dict(seed=seed, n_out=n_out, condition="irls_gn_independent",
                    objective=huber_obj(r), ginf=float(np.max(np.abs(grad(J, r)))),
                    nfev=nfev_irls, status=-1,
                    rmse=float(np.sqrt(np.mean((x_irls - x_true) ** 2))), **diag0))
    return out

def lsmr_direct(seed=0, n_out=60):
    """One transformed linear system at x0: LSMR iterations native vs nocurv."""
    J, y, x_true, _ = build(seed, n_out)
    r = J @ np.zeros(len(x_true)) - y
    z = (r / C) ** 2
    rho_p = np.where(z <= 1, 1.0, 1.0 / np.sqrt(np.maximum(z, 1e-300)))
    res = {}
    for name, q in [("native", np.where(z <= 1, 1.0, 0.0)), ("nocurv", rho_p)]:
        qc = np.maximum(q, EPS)
        A = np.sqrt(qc)[:, None] * J
        b = -(rho_p * r / np.sqrt(qc))
        sol = lsmr(A, b, atol=1e-6, btol=1e-6, conlim=1e8)
        res[name] = dict(itn=int(sol[2]), istop=int(sol[1]),
                         step_norm=float(np.linalg.norm(sol[0])),
                         b_norm=float(np.linalg.norm(b)))
    return res

if __name__ == "__main__":
    rows = []
    for seed in range(5):
        rows += run_one(seed, 60)
    for n_out in [0, 1, 5, 20, 60]:
        rows += run_one(0, n_out)
    with open("synthetic_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    meta = dict(python=platform.python_version(), scipy=scipy.__version__,
                numpy=np.__version__, eps=EPS, lsmr_direct_seed0=lsmr_direct(0, 60))
    json.dump(meta, open("synthetic_meta.json", "w"), indent=2)
    for row in rows:
        if row["seed"] == 0:
            print(row["n_out"], row["condition"], "obj=%.3f" % row["objective"],
                  "ginf=%.2e" % row["ginf"], "nfev", row["nfev"],
                  "rmse=%.4f" % row["rmse"], "D=%.2e" % row["D"],
                  "clamped", row["n_clamped"])
    print(json.dumps(meta, indent=2))
