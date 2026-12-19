"""Exact constants for the misspecified-feature ablation: drop the six cross terms x_i x_j (keep 1, x, x_i^2).
Reuses the degree-four moment closure of verify_constants.py, restricted to the kept features."""
import numpy as np, runpy, io, contextlib
import tdoja_bench as B
KEEP = np.arange(9)
def constants():
    with contextlib.redirect_stdout(io.StringIO()):
        g = runpy.run_path('verify_constants.py')
    A, Er, m, E, phi = g['A'], np.array(g['Er']), g['m'], g['E'], g['phi']
    As, bs = A[np.ix_(KEEP, KEEP)], Er[KEEP]
    th = np.zeros(15); th[KEEP] = np.linalg.solve(As, bs)
    muA = np.linalg.eigvalsh((As + As.T) / 2).min()
    minre = np.linalg.eigvals(As).real.min()
    Phi = np.array([[E(phi[i] * phi[j]) for j in range(15)] for i in range(15)])
    dth = th - B.THETA_STAR
    approx_err = dth @ Phi @ dth                     # E_mu[(V_theta - V*)^2]
    Vvar = B.THETA_STAR @ Phi @ B.THETA_STAR - (B.THETA_STAR @ np.array([E(f) for f in phi])) ** 2
    C = B.cov_of_theta(th); lam, ev = np.linalg.eigh(C); lam, ev = lam[::-1], ev[:, ::-1]
    U = np.ascontiguousarray(ev[:, :2])
    return dict(theta=th, muA=muA, minre=minre, approx_err=approx_err, Vvar=Vvar, C=C, lam=lam, U=U,
                gap=lam[1] - lam[2], sub_angle=2 - np.linalg.norm(B.USTAR.T @ U) ** 2)
if __name__ == '__main__':
    c = constants()
    for k in ('muA', 'minre', 'approx_err', 'Vvar', 'gap', 'sub_angle'):
        print(k, c[k])
    print('lam', c['lam'], '|theta|', np.linalg.norm(c['theta']), 'a* =', 1 / (2 * c['muA']))
