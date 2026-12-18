"""Rebuild of the bounded linear-quadratic TD--Oja benchmark (manuscript Sec. VII-VIII).

One environment trajectory per seed drives: a projected TD(0) critic with
alpha_t = a/(t+t0), and for each q a coupled Oja run (gradient of the current
critic) and an oracle Oja run (gradient of theta*), all sharing the trajectory
and the initial subspace W0.
"""
import numpy as np
from numba import njit
from scipy import linalg

F = np.array([[.78, .10, 0, 0], [-.08, .72, .12, 0], [0, -.10, .68, .10], [0, 0, -.08, .62]])
Qm = np.diag([1, .7, .45, .25]); ZETA = .05; GAMMA = .95
CR = np.sqrt(3) * .5; CE = np.sqrt(3) * .25
Sx = linalg.solve_discrete_lyapunov(np.sqrt(1 - ZETA) * F, ZETA * .25 * np.eye(4) + (1 - ZETA) * .0625 * np.eye(4))
PQ = linalg.solve_discrete_lyapunov(np.sqrt(GAMMA * (1 - ZETA)) * F.T, Qm)
CSTAR = 4 * PQ @ Sx @ PQ
LAM, EV = np.linalg.eigh(CSTAR); LAM = LAM[::-1]; EV = EV[:, ::-1]
K = 2
USTAR = np.ascontiguousarray(EV[:, :K])
GAP = LAM[K - 1] - LAM[K]
C0 = -GAMMA / (1 - GAMMA) * ((1 - ZETA) * np.trace(PQ * .0625) + ZETA * np.trace(PQ * .25))
PAIRS = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
THETA_STAR = np.concatenate([[C0], np.zeros(4), -np.diag(PQ), [-2 * PQ[i, j] for i, j in PAIRS]])
TOPSUM = LAM[:K].sum()


@njit(cache=True)
def feats(x, out):
    out[0] = 1.0
    for i in range(4):
        out[1 + i] = x[i]; out[5 + i] = x[i] * x[i]
    c = 9
    for i in range(4):
        for j in range(i + 1, 4):
            out[c] = x[i] * x[j]; c += 1


@njit(cache=True)
def grad(th, x, g):
    for l in range(4):
        g[l] = th[1 + l] + 2.0 * th[5 + l] * x[l]
    c = 9
    for i in range(4):
        for j in range(i + 1, 4):
            g[i] += th[c] * x[j]; g[j] += th[c] * x[i]; c += 1


@njit(cache=True)
def oja_step(W, g, beta):
    # W <- qf(W + beta (I - W W^T) g g^T W), k = 2, Gram-Schmidt
    s0 = 0.0; s1 = 0.0
    for i in range(4):
        s0 += g[i] * W[i, 0]; s1 += g[i] * W[i, 1]
    # (I - WW^T) g
    p0 = 0.0; p1 = 0.0
    for i in range(4):
        p0 += W[i, 0] * g[i]; p1 += W[i, 1] * g[i]
    for i in range(4):
        r = g[i] - W[i, 0] * p0 - W[i, 1] * p1
        W[i, 0] += beta * r * s0; W[i, 1] += beta * r * s1
    n = 0.0
    for i in range(4):
        n += W[i, 0] ** 2
    n = np.sqrt(n)
    for i in range(4):
        W[i, 0] /= n
    d = 0.0
    for i in range(4):
        d += W[i, 0] * W[i, 1]
    for i in range(4):
        W[i, 1] -= d * W[i, 0]
    n = 0.0
    for i in range(4):
        n += W[i, 1] ** 2
    n = np.sqrt(n)
    for i in range(4):
        W[i, 1] /= n


@njit(cache=True)
def eta_ef(W, U):
    # M = U^T W (2x2); e_F = k - ||M||_F^2; eta = sigma_min(M)^2
    m00 = m01 = m10 = m11 = 0.0
    for i in range(4):
        m00 += U[i, 0] * W[i, 0]; m01 += U[i, 0] * W[i, 1]
        m10 += U[i, 1] * W[i, 0]; m11 += U[i, 1] * W[i, 1]
    fro = m00 * m00 + m01 * m01 + m10 * m10 + m11 * m11
    det = m00 * m11 - m01 * m10
    disc = fro * fro - 4 * det * det
    if disc < 0: disc = 0.0
    eta = 0.5 * (fro - np.sqrt(disc))
    return eta, 2.0 - fro


@njit(cache=True)
def vdef(W, C, topsum):
    t = 0.0
    for c in range(2):
        for i in range(4):
            for j in range(4):
                t += W[i, c] * C[i, j] * W[j, c]
    return topsum - t


@njit(cache=True)
def run(seed, W0, a, t0, b, qs, Tmax, ckpts, Fm, Qd, zeta, gamma, cr, ce, radius,
        th_star, U, C, topsum, v_in, eta_loc):
    np.random.seed(seed)
    nq = qs.shape[0]; nc = ckpts.shape[0]
    nr = 2 * nq                      # runs: [coupled q0..q3, oracle q0..q3]
    Ws = np.empty((nr, 4, 2))
    for r in range(nr):
        Ws[r] = W0
    th = np.zeros(15)
    x = np.empty(4); xn = np.empty(4)
    for i in range(4):
        x[i] = (2 * np.random.random() - 1) * cr
    phi = np.empty(15); phin = np.empty(15)
    g = np.empty(4); gs = np.empty(4)
    ef_out = np.empty((nr, nc)); v_out = np.empty((nr, nc)); crit = np.empty(nc); crit_g = np.empty(nc); thetas = np.empty((nc, 15))
    min_eta = np.ones(nr) * 10.0; min_eta_t = np.zeros(nr, dtype=np.int64)
    tau_in = -np.ones(nr, dtype=np.int64)        # first t with V <= v_in
    exits = np.zeros(nr, dtype=np.int64)          # #times eta < eta_loc after tau_in (counted on downcrossings)
    last_exit = -np.ones(nr, dtype=np.int64)
    below = np.zeros(nr, dtype=np.bool_)
    ci = 0
    feats(x, phi)
    for t in range(Tmax + 1):
        # record W_t
        while ci < nc and ckpts[ci] == t:
            e2 = 0.0
            for j in range(15):
                e2 += (th[j] - th_star[j]) ** 2
            crit[ci] = e2
            thetas[ci] = th
            crit_g[ci] = e2 - (th[0] - th_star[0]) ** 2   # error in gradient-relevant (non-constant) coordinates
            for r in range(nr):
                eta, ef = eta_ef(Ws[r], U)
                ef_out[r, ci] = ef; v_out[r, ci] = vdef(Ws[r], C, topsum)
            ci += 1
        if t == Tmax:
            break
        # diagnostics on W_t
        for r in range(nr):
            eta, ef = eta_ef(Ws[r], U)
            if eta < min_eta[r]:
                min_eta[r] = eta; min_eta_t[r] = t
            if tau_in[r] < 0:
                if vdef(Ws[r], C, topsum) <= v_in:
                    tau_in[r] = t
            else:
                if eta < eta_loc:
                    if not below[r]:
                        exits[r] += 1; last_exit[r] = t
                    below[r] = True
                else:
                    below[r] = False
        # transition
        rew = 0.0
        for i in range(4):
            rew -= Qd[i] * x[i] * x[i]
        if np.random.random() < zeta:
            for i in range(4):
                xn[i] = (2 * np.random.random() - 1) * cr
        else:
            for i in range(4):
                s = 0.0
                for j in range(4):
                    s += Fm[i, j] * x[j]
                xn[i] = s + (2 * np.random.random() - 1) * ce
        feats(xn, phin)
        # gradients at X_t with current critic theta_t
        grad(th, x, g); grad(th_star, x, gs)
        for k in range(nq):
            beta = b / (t + t0) ** qs[k]
            oja_step(Ws[k], g, beta)
            oja_step(Ws[nq + k], gs, beta)
        # TD
        v = 0.0; vn = 0.0
        for j in range(15):
            v += th[j] * phi[j]; vn += th[j] * phin[j]
        delta = rew + gamma * vn - v
        al = a / (t + t0)
        nrm = 0.0
        for j in range(15):
            th[j] += al * delta * phi[j]; nrm += th[j] ** 2
        nrm = np.sqrt(nrm)
        if nrm > radius:
            for j in range(15):
                th[j] *= radius / nrm
        for i in range(4):
            x[i] = xn[i]
        for j in range(15):
            phi[j] = phin[j]
    return ef_out, v_out, crit, crit_g, min_eta, min_eta_t, tau_in, exits, last_exit, thetas


def cov_of_theta(th):
    """C(theta) = E_mu[g g^T] with g = c + A x (stationary mean of x is zero)."""
    c = th[1:5]; A = np.diag(2 * th[5:9])
    for k, (i, j) in enumerate(PAIRS):
        A[i, j] = A[j, i] = th[9 + k]
    return np.outer(c, c) + A @ Sx @ A.T


QS = np.array([0.55, 2 / 3, 0.85, 1.0])


def run_seed(seed, a=20.0, Tmax=200_000, ckpts=None, t0=500.0, b=3.0, eta_loc=0.5):
    W0 = np.linalg.qr(np.random.default_rng(seed + 3000).standard_normal((4, 2)))[0]
    v_in = GAP * (1 - eta_loc) / 4
    return run(seed, np.ascontiguousarray(W0), a, t0, b, QS, Tmax, np.asarray(ckpts, dtype=np.int64),
               F, np.diag(Qm).copy(), ZETA, GAMMA, CR, CE, 100.0, THETA_STAR, USTAR, CSTAR, TOPSUM, v_in, eta_loc)
