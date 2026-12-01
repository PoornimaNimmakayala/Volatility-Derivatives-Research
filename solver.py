"""Original dissertation solver excerpt; standalone, no market data."""
import numpy as np
from scipy.optimize import minimize, Bounds
from scipy.special import logsumexp
GAPS = []
def solve_entropic(lam, weights, payoffs_, ask_, bid_, qa_, qb_, liab=None, budget=1e5, kappa=0.0, w_hat_=1e5):
    m, S = payoffs_.shape
    liab_ = np.zeros(S) if liab is None else np.asarray(liab, float)
    qa_ = np.asarray(qa_, float); qb_ = np.asarray(qb_, float)
    ib = np.where(qa_ > 0)[0]; js = np.where(qb_ > 0)[0]; mb, ms = len(ib), len(js)
    Bm = payoffs_[ib] * qa_[ib, None] / w_hat_
    Sm = payoffs_[js] * qb_[js, None] / w_hat_
    a_ = lam / w_hat_ * liab_ + np.log(np.maximum(weights, 1e-300))
    crow = np.concatenate([(np.asarray(ask_, float)[ib] + kappa) * qa_[ib] / w_hat_,
                           -(np.asarray(bid_, float)[js] - kappa) * qb_[js] / w_hat_])
    G = -lam * (np.vstack([Bm, -Sm]).T - np.outer(np.ones(S), crow))
    zc = a_ - lam * budget / w_hat_
    def f(v):  return logsumexp(zc + G @ v) / lam
    def g(v):  z = zc + G @ v; return (G.T @ np.exp(z - logsumexp(z))) / lam
    def h(v):
        z = zc + G @ v; p = np.exp(z - logsumexp(z)); q = G.T @ p
        return ((G.T * p) @ G - np.outer(q, q)) / lam
    fg = lambda v: (f(v), g(v))
    r0 = minimize(fg, np.full(mb + ms, 0.05), jac=True, method='L-BFGS-B', bounds=[(0, 1)] * (mb + ms),
                  options=dict(maxiter=20000, maxfun=200000, ftol=1e-16, gtol=1e-11, maxcor=60))
    def fw_gap(v):
        gv = g(v); return float(np.sum(np.maximum(gv, 0) * v + np.maximum(-gv, 0) * (1 - v)))
    best_v, best_gap = None, np.inf
    for start, ibp in ((np.clip(r0.x, 1e-9, 1 - 1e-9), 1e-6), (np.clip(r0.x, 1e-6, 1 - 1e-6), 1e-4), (np.full(mb + ms, 0.05), 1e-3)):
        r1 = minimize(f, start, jac=g, hess=h, method='trust-constr', bounds=Bounds(np.zeros(mb + ms), np.ones(mb + ms)),
                      options=dict(gtol=1e-13, xtol=1e-15, maxiter=5000, barrier_tol=1e-14, initial_barrier_parameter=ibp))
        v_ = np.clip(r1.x, 0, 1); gp = fw_gap(v_)
        if gp < best_gap: best_v, best_gap = v_, gp
        if best_gap <= 1e-7: break                      # certified; otherwise retry from another starting point
    v, gap = best_v, best_gap
    if gap > 1e-7: raise RuntimeError(f"solver did not certify optimality (gap bound {gap:.2e})")
    GAPS.append(gap)
    xb = np.zeros(m); xs = np.zeros(m)
    xb[ib] = v[:mb] * qa_[ib]; xs[js] = v[mb:] * qb_[js]
    return dict(obj=f(v), xnet=xb - xs, xb=xb, xs=xs, cash=(budget / w_hat_ - crow @ v) * w_hat_, gap=gap)

